import hashlib
import re

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st


st.set_page_config(page_title="Transformer Sequence Visualizer", layout="wide")


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"\w+|[^\w\s]", text)
    return tokens or ["<empty>"]


def build_vocab(tokens: list[str]) -> dict[str, int]:
    vocab: dict[str, int] = {}
    for token in tokens:
        if token not in vocab:
            vocab[token] = len(vocab)
    return vocab


def token_vector(token: str, dim: int, seed: int) -> np.ndarray:
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    token_seed = (int(token_hash[:8], 16) + seed) % (2**32)
    rng = np.random.default_rng(token_seed)
    return rng.normal(loc=0.0, scale=0.45, size=(dim,))


def positional_encoding(seq_len: int, d_model: int) -> np.ndarray:
    positions = np.arange(seq_len)[:, np.newaxis]
    dims = np.arange(d_model)[np.newaxis, :]
    angle_rates = 1 / np.power(10000, (2 * (dims // 2)) / float(d_model))
    angle_rads = positions * angle_rates

    pe = np.zeros((seq_len, d_model))
    pe[:, 0::2] = np.sin(angle_rads[:, 0::2])
    pe[:, 1::2] = np.cos(angle_rads[:, 1::2])
    return pe


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def layer_norm(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps)


def nearest_valid_heads(d_model: int, requested_heads: int) -> int:
    valid = [h for h in range(1, d_model + 1) if d_model % h == 0]
    candidates = [h for h in valid if h <= requested_heads]
    if candidates:
        return max(candidates)
    return min(valid)


def init_transformer_weights(
    n_layers: int,
    d_model: int,
    n_heads: int,
    d_ff: int,
    seed: int,
) -> list[dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed + 2026)
    d_head = d_model // n_heads
    scale = 1 / np.sqrt(d_model)

    layers: list[dict[str, np.ndarray]] = []
    for _ in range(n_layers):
        layer = {
            "wq": rng.normal(0, scale, (n_heads, d_model, d_head)),
            "wk": rng.normal(0, scale, (n_heads, d_model, d_head)),
            "wv": rng.normal(0, scale, (n_heads, d_model, d_head)),
            "wo": rng.normal(0, scale, (d_model, d_model)),
            "w1": rng.normal(0, scale, (d_model, d_ff)),
            "b1": rng.normal(0, scale, (d_ff,)),
            "w2": rng.normal(0, scale, (d_ff, d_model)),
            "b2": rng.normal(0, scale, (d_model,)),
        }
        layers.append(layer)
    return layers


def transformer_forward(
    x0: np.ndarray,
    layers: list[dict[str, np.ndarray]],
    n_heads: int,
) -> tuple[list[np.ndarray], list[dict[str, np.ndarray]]]:
    states = [x0.copy()]
    layer_summaries: list[dict[str, np.ndarray]] = []

    x = x0.copy()
    for layer in layers:
        d_head = layer["wq"].shape[-1]
        head_outputs = []
        head_details = []

        for h in range(n_heads):
            q = x @ layer["wq"][h]
            k = x @ layer["wk"][h]
            v = x @ layer["wv"][h]
            scores = (q @ k.T) / np.sqrt(d_head)
            attn = softmax(scores, axis=-1)
            out = attn @ v

            head_outputs.append(out)
            head_details.append(
                {
                    "q": q,
                    "k": k,
                    "v": v,
                    "scores": scores,
                    "attn": attn,
                    "out": out,
                }
            )

        concat = np.concatenate(head_outputs, axis=-1)
        mha_out = concat @ layer["wo"]

        residual_1 = x + mha_out
        norm_1 = layer_norm(residual_1)

        hidden = np.maximum(0.0, norm_1 @ layer["w1"] + layer["b1"])
        ffn_out = hidden @ layer["w2"] + layer["b2"]

        residual_2 = norm_1 + ffn_out
        norm_2 = layer_norm(residual_2)

        layer_summaries.append(
            {
                "input": x,
                "heads": head_details,
                "concat": concat,
                "mha_out": mha_out,
                "residual_1": residual_1,
                "norm_1": norm_1,
                "ffn_hidden": hidden,
                "ffn_out": ffn_out,
                "residual_2": residual_2,
                "norm_2": norm_2,
            }
        )

        x = norm_2
        states.append(x)

    return states, layer_summaries


def render_matrix_heatmap(
    matrix: np.ndarray,
    row_labels: list[str],
    col_labels: list[str],
    title: str,
    height: int = 320,
) -> None:
    heat_df = pd.DataFrame(matrix, index=row_labels, columns=col_labels)
    long_df = (
        heat_df.reset_index()
        .rename(columns={"index": "row"})
        .melt(id_vars="row", var_name="col", value_name="value")
    )

    chart = (
        alt.Chart(long_df)
        .mark_rect()
        .encode(
            x=alt.X("col:O", title="Dimension / Key"),
            y=alt.Y("row:O", title="Token / Query", sort=row_labels),
            color=alt.Color("value:Q", scale=alt.Scale(scheme="tealblues"), title="Value"),
            tooltip=["row", "col", alt.Tooltip("value:Q", format=".4f")],
        )
        .properties(title=title, height=height)
    )
    st.altair_chart(chart, use_container_width=True)


def render_token_chips(tokens: list[str]) -> None:
    chips = " ".join(
        [
            (
                "<span style='display:inline-block;margin:4px;padding:6px 10px;"
                "border-radius:999px;background:#E6F3F1;color:#0B3D3B;font-weight:600;'>"
                f"{i}: {tok}</span>"
            )
            for i, tok in enumerate(tokens)
        ]
    )
    st.markdown(chips, unsafe_allow_html=True)


def explain_block(what: str, how: str, observe: str) -> None:
    st.markdown(
        f"""
**What is happening?**  
{what}

**How is it happening?**  
{how}

**What should you observe?**  
{observe}
"""
    )


st.markdown("""
<style>
.block-container {
    max-width: 1300px;
    padding-top: 1.2rem;
}
h1, h2, h3 {
    letter-spacing: 0.02em;
}
</style>
""", unsafe_allow_html=True)

st.title("Transformer Sequence Visualizer")
st.write(
    "Explore how token embeddings evolve through positional encoding, attention, "
    "feedforward transformations, residual paths, and stacked layers."
)

with st.expander("New here? Read this first", expanded=True):
    st.markdown(
        """
This app simulates the flow inside a Transformer block by block.

1. Start in Tab 1 to see how text becomes token vectors.
2. Move to Tab 2 to see how position is added to each token.
3. In Tabs 3 and 4, inspect how tokens attend to other tokens.
4. In Tab 5, see how each token is transformed by a feedforward network.
5. In Tab 6, observe why residual connections and normalization stabilize values.
6. In Tab 7, track how a token representation changes across layers.

Tip: change one control at a time (layers, heads, dimension) and watch how visuals shift.
"""
    )

with st.sidebar:
    st.header("Controls")
    with st.expander("How to use these controls", expanded=True):
        st.markdown(
            """
**Input text**: Enter a short sentence (5-15 tokens works best for readable visuals).

**Number of layers**: More layers show deeper contextual transformation. Start with 2, then increase.

**Number of attention heads**: More heads means more parallel attention patterns. Try 2 vs 8 to compare diversity.

**Embedding dimension**: Size of each token vector. Higher values increase detail and chart density.

**FFN width multiplier**: Controls internal FFN size as `d_ff = d_model * multiplier`. Higher values create richer token transforms.

**Random seed**: Keeps the same random projections so runs are reproducible. Change seed to generate a new behavior pattern.

**Show attention maps**: Turn on/off full token-to-token heatmaps for cleaner or deeper analysis.

**Show positional encoding**: Toggle to inspect how position signals are added before attention.

Suggested workflow:
1. Keep seed fixed.
2. Change one control at a time.
3. Watch how Tabs 3, 4, and 7 react.
"""
        )
    input_text = st.text_area(
        "Input text",
        value="The cat sat on the mat because it was warm.",
        height=100,
    )
    requested_layers = st.slider("Number of layers", 1, 6, 2)
    requested_heads = st.slider("Number of attention heads", 1, 8, 4)
    d_model = st.slider("Embedding dimension", 8, 64, 32, step=8)
    ff_mult = st.slider("FFN width multiplier", 2, 6, 4)
    seed = st.slider("Random seed", 0, 999, 42)
    show_attention_maps = st.toggle("Show attention maps", value=True)
    show_positional = st.toggle("Show positional encoding", value=True)

max_tokens = 18
tokens = tokenize(input_text.strip())
if len(tokens) > max_tokens:
    st.warning(
        f"Input has {len(tokens)} tokens; using first {max_tokens} to keep visuals readable."
    )
    tokens = tokens[:max_tokens]

seq_len = len(tokens)
row_labels = [f"{i}: {tok}" for i, tok in enumerate(tokens)]

vocab = build_vocab(tokens)
token_ids = [vocab[t] for t in tokens]

embeddings = np.vstack([token_vector(tok, d_model, seed) for tok in tokens])
pos_enc = positional_encoding(seq_len, d_model)
x0 = embeddings + pos_enc

n_heads = nearest_valid_heads(d_model, requested_heads)
if n_heads != requested_heads:
    st.sidebar.warning(
        f"Adjusted heads from {requested_heads} to {n_heads} so embedding dimension is divisible."
    )

d_ff = d_model * ff_mult
weights = init_transformer_weights(
    n_layers=requested_layers,
    d_model=d_model,
    n_heads=n_heads,
    d_ff=d_ff,
    seed=seed,
)
states, layer_summaries = transformer_forward(x0, weights, n_heads=n_heads)

tabs = st.tabs(
    [
        "1) Tokenization",
        "2) Positional Encoding",
        "3) Self-Attention",
        "4) Multi-Head Attention",
        "5) Feedforward Network",
        "6) Residual + LayerNorm",
        "7) Layer-wise Context",
    ]
)

with tabs[0]:
    st.subheader("Tokenization and Input Representation")
    explain_block(
        "Text is split into pieces called tokens, and each token gets a numeric ID and a dense vector.",
        "The tokenizer creates token boundaries, then an embedding lookup converts each token into a vector of length d_model.",
        "Nearby shades in the embedding heatmap suggest similar numeric patterns, but these vectors are still context-free.",
    )

    st.caption("Token sequence")
    render_token_chips(tokens)

    id_chart_df = pd.DataFrame(
        {
            "position": list(range(seq_len)),
            "token_id": token_ids,
            "token": tokens,
        }
    )
    id_chart = (
        alt.Chart(id_chart_df)
        .mark_bar(color="#1F7A8C")
        .encode(
            x=alt.X("position:O", title="Position"),
            y=alt.Y("token_id:Q", title="Token index"),
            tooltip=["position", "token", "token_id"],
        )
        .properties(title="Token to Index Mapping")
    )
    st.altair_chart(id_chart, use_container_width=True)

    st.caption("Embedding heatmap")
    render_matrix_heatmap(
        embeddings,
        row_labels,
        [f"d{i}" for i in range(d_model)],
        title="Initial Token Embeddings",
        height=360,
    )

with tabs[1]:
    st.subheader("Positional Encoding")
    explain_block(
        "Transformers do not know word order by default, so we add a position pattern to each token vector.",
        "A sinusoidal encoding is computed for each position and dimension, then added element-wise to the embedding.",
        "For the same token at different positions, the combined line plot changes because the position component is different.",
    )

    if show_positional:
        st.caption("Sinusoidal positional encoding")
        render_matrix_heatmap(
            pos_enc,
            row_labels,
            [f"d{i}" for i in range(d_model)],
            title="Positional Encoding Pattern",
            height=360,
        )

    st.caption("Embedding + positional encoding")
    render_matrix_heatmap(
        x0,
        row_labels,
        [f"d{i}" for i in range(d_model)],
        title="Combined Input Representation",
        height=360,
    )

    selected_pos = st.slider("Inspect token position", 0, seq_len - 1, 0, key="pos_tab")
    compare_df = pd.DataFrame(
        {
            "dimension": [f"d{i}" for i in range(d_model)],
            "embedding": embeddings[selected_pos],
            "position": pos_enc[selected_pos],
            "combined": x0[selected_pos],
        }
    )
    compare_long = compare_df.melt(id_vars="dimension", var_name="component", value_name="value")
    compare_chart = (
        alt.Chart(compare_long)
        .mark_line(point=True)
        .encode(
            x=alt.X("dimension:O", title="Embedding dimension"),
            y=alt.Y("value:Q", title="Value"),
            color=alt.Color("component:N", title="Component"),
            tooltip=["dimension", "component", alt.Tooltip("value:Q", format=".4f")],
        )
        .properties(title=f"Position {selected_pos} representation breakdown")
    )
    st.altair_chart(compare_chart, use_container_width=True)

with tabs[2]:
    st.subheader("Self-Attention Mechanism")
    explain_block(
        "Each token asks a question (Query) and compares with all other tokens (Keys) to decide relevance.",
        "We compute scores with Q.K^T, scale by sqrt(d_head), apply softmax, then use those weights to blend Values.",
        "Bars and heatmaps show which tokens contribute most to the selected query token.",
    )

    layer_idx = st.slider("Layer", 1, requested_layers, 1, key="sa_layer") - 1
    head_idx = st.slider("Head", 1, n_heads, 1, key="sa_head") - 1
    query_idx = st.slider("Query token index", 0, seq_len - 1, 0, key="sa_query")

    head = layer_summaries[layer_idx]["heads"][head_idx]
    token_label = row_labels[query_idx]
    st.write(f"Inspecting query token: **{token_label}**")

    qkv_df = pd.DataFrame(
        {
            "dimension": [f"h{head_idx}_d{i}" for i in range(head["q"].shape[1])],
            "Q": head["q"][query_idx],
            "K": head["k"][query_idx],
            "V": head["v"][query_idx],
        }
    )
    qkv_long = qkv_df.melt(id_vars="dimension", var_name="vector", value_name="value")
    qkv_chart = (
        alt.Chart(qkv_long)
        .mark_line(point=True)
        .encode(
            x=alt.X("dimension:O", title="Head dimension"),
            y=alt.Y("value:Q", title="Vector value"),
            color=alt.Color("vector:N", title="Q/K/V"),
            tooltip=["dimension", "vector", alt.Tooltip("value:Q", format=".4f")],
        )
        .properties(title="Query, Key, Value vectors")
    )
    st.altair_chart(qkv_chart, use_container_width=True)

    score_df = pd.DataFrame(
        {
            "token": row_labels,
            "raw_score": head["scores"][query_idx],
            "attention_weight": head["attn"][query_idx],
        }
    ).sort_values("attention_weight", ascending=False)
    score_chart = (
        alt.Chart(score_df)
        .mark_bar()
        .encode(
            x=alt.X("token:N", sort="-y", title="Attended token"),
            y=alt.Y("attention_weight:Q", title="Softmax weight"),
            color=alt.Color("raw_score:Q", scale=alt.Scale(scheme="blueorange"), title="Raw score"),
            tooltip=["token", alt.Tooltip("raw_score:Q", format=".4f"), alt.Tooltip("attention_weight:Q", format=".4f")],
        )
        .properties(title="Attention distribution for selected query")
    )
    st.altair_chart(score_chart, use_container_width=True)

    if show_attention_maps:
        st.caption("Attention matrix (rows = query token, columns = key token)")
        render_matrix_heatmap(
            head["attn"],
            row_labels,
            row_labels,
            title=f"Layer {layer_idx + 1}, Head {head_idx + 1} Attention",
            height=380,
        )

with tabs[3]:
    st.subheader("Multi-Head Attention")
    explain_block(
        "Instead of one attention view, the model uses multiple heads in parallel.",
        "Each head has different projection matrices, so it learns different relevance patterns over the same tokens.",
        "Compare head heatmaps: one head may focus sharply on one token, another may spread attention broadly.",
    )

    layer_idx = st.slider("Layer", 1, requested_layers, 1, key="mha_layer") - 1
    query_idx = st.slider("Query token index", 0, seq_len - 1, 0, key="mha_query")

    summary_rows = []
    for h in range(n_heads):
        attn_row = layer_summaries[layer_idx]["heads"][h]["attn"][query_idx]
        top_idx = int(np.argmax(attn_row))
        entropy = -float(np.sum(attn_row * np.log(attn_row + 1e-9)))
        summary_rows.append(
            {
                "head": h,
                "top_attended_token": row_labels[top_idx],
                "top_weight": float(attn_row[top_idx]),
                "attention_entropy": entropy,
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    top_weight_chart = (
        alt.Chart(summary_df)
        .mark_bar(color="#1D4E89")
        .encode(
            x=alt.X("head:O", title="Head"),
            y=alt.Y("top_weight:Q", title="Top attention weight"),
            tooltip=["head", "top_attended_token", alt.Tooltip("top_weight:Q", format=".4f")],
        )
        .properties(title="Peak focus by head")
    )
    entropy_chart = (
        alt.Chart(summary_df)
        .mark_bar(color="#D1495B")
        .encode(
            x=alt.X("head:O", title="Head"),
            y=alt.Y("attention_entropy:Q", title="Attention entropy"),
            tooltip=["head", "top_attended_token", alt.Tooltip("attention_entropy:Q", format=".4f")],
        )
        .properties(title="Spread of attention by head")
    )
    col_a, col_b = st.columns(2)
    with col_a:
        st.altair_chart(top_weight_chart, use_container_width=True)
    with col_b:
        st.altair_chart(entropy_chart, use_container_width=True)

    if show_attention_maps:
        cols = st.columns(2)
        for h in range(n_heads):
            with cols[h % 2]:
                st.caption(f"Head {h} attention")
                render_matrix_heatmap(
                    layer_summaries[layer_idx]["heads"][h]["attn"],
                    row_labels,
                    row_labels,
                    title=f"Head {h} matrix",
                    height=260,
                )

with tabs[4]:
    st.subheader("Feedforward Network (FFN)")
    explain_block(
        "After attention mixes context, each token is passed through a small neural network independently.",
        "The FFN applies Linear -> ReLU -> Linear for every token vector, increasing non-linear expressiveness.",
        "Look at the hidden activation bars to see which internal features fire strongly.",
    )

    layer_idx = st.slider("Layer", 1, requested_layers, 1, key="ffn_layer") - 1
    token_idx = st.slider("Token index", 0, seq_len - 1, 0, key="ffn_token")

    layer = layer_summaries[layer_idx]
    ffn_compare = pd.DataFrame(
        {
            "dimension": [f"d{i}" for i in range(d_model)],
            "norm_1_input": layer["norm_1"][token_idx],
            "ffn_output": layer["ffn_out"][token_idx],
            "residual_2_before_norm": layer["residual_2"][token_idx],
        }
    )
    ffn_long = ffn_compare.melt(id_vars="dimension", var_name="stage", value_name="value")
    ffn_chart = (
        alt.Chart(ffn_long)
        .mark_line(point=False)
        .encode(
            x=alt.X("dimension:O", title="Dimension"),
            y=alt.Y("value:Q", title="Activation value"),
            color=alt.Color("stage:N", title="Stage"),
            tooltip=["dimension", "stage", alt.Tooltip("value:Q", format=".4f")],
        )
        .properties(title="Token representation before and after FFN")
    )
    st.altair_chart(ffn_chart, use_container_width=True)

    hidden_preview = min(32, d_ff)
    hidden_df = pd.DataFrame(
        {
            "hidden_dim": list(range(hidden_preview)),
            "activation": layer["ffn_hidden"][token_idx][:hidden_preview],
        }
    )
    hidden_chart = (
        alt.Chart(hidden_df)
        .mark_bar(color="#3E8914")
        .encode(
            x=alt.X("hidden_dim:O", title="Hidden dimension"),
            y=alt.Y("activation:Q", title="ReLU activation"),
            tooltip=["hidden_dim", alt.Tooltip("activation:Q", format=".4f")],
        )
        .properties(title=f"FFN hidden activations (first {hidden_preview} dims)")
    )
    st.altair_chart(hidden_chart, use_container_width=True)

with tabs[5]:
    st.subheader("Residual Connections and Layer Normalization")
    explain_block(
        "Residual paths keep old information available, and layer normalization keeps values numerically stable.",
        "We add the new transformation back to the previous state, then normalize each token vector by its mean and variance.",
        "Notice how standard deviation and norms become more controlled after normalization stages.",
    )

    layer_idx = st.slider("Layer", 1, requested_layers, 1, key="rn_layer") - 1
    token_idx = st.slider("Token index", 0, seq_len - 1, 0, key="rn_token")

    layer = layer_summaries[layer_idx]
    stage_vectors = {
        "input": layer["input"][token_idx],
        "mha_out": layer["mha_out"][token_idx],
        "residual_1": layer["residual_1"][token_idx],
        "norm_1": layer["norm_1"][token_idx],
        "ffn_out": layer["ffn_out"][token_idx],
        "residual_2": layer["residual_2"][token_idx],
        "norm_2": layer["norm_2"][token_idx],
    }

    stats = []
    for name, vec in stage_vectors.items():
        stats.append(
            {
                "stage": name,
                "mean": float(np.mean(vec)),
                "std": float(np.std(vec)),
                "l2_norm": float(np.linalg.norm(vec)),
            }
        )
    stats_df = pd.DataFrame(stats)
    stats_long = stats_df.melt(id_vars="stage", var_name="metric", value_name="value")
    stats_chart = (
        alt.Chart(stats_long)
        .mark_bar()
        .encode(
            x=alt.X("stage:N", title="Stage"),
            y=alt.Y("value:Q", title="Value"),
            color=alt.Color("metric:N", title="Metric"),
            tooltip=["stage", "metric", alt.Tooltip("value:Q", format=".4f")],
        )
        .properties(title="Residual and normalization statistics")
    )
    st.altair_chart(stats_chart, use_container_width=True)

    stage_traj_df = pd.DataFrame(
        {
            "stage": list(stage_vectors.keys()),
            "tracked_dim": [vec[0] for vec in stage_vectors.values()],
        }
    )
    stage_chart = (
        alt.Chart(stage_traj_df)
        .mark_line(point=True, color="#7A3E9D")
        .encode(
            x=alt.X("stage:N", title="Stage"),
            y=alt.Y("tracked_dim:Q", title="Dimension d0 value"),
            tooltip=["stage", alt.Tooltip("tracked_dim:Q", format=".4f")],
        )
        .properties(title="How one feature changes through residual + norm")
    )
    st.altair_chart(stage_chart, use_container_width=True)

with tabs[6]:
    st.subheader("Stacked Layers and Contextual Representation")
    explain_block(
        "A Transformer stacks many layers, so token vectors are repeatedly refined using context.",
        "Each layer applies attention + FFN + residual + normalization, and the output becomes the next layer input.",
        "If cosine with input drops across layers, the token meaning is being reshaped by surrounding words.",
    )

    token_idx = st.slider("Track token index", 0, seq_len - 1, 0, key="layer_token")
    dim_idx = st.slider("Track embedding dimension", 0, d_model - 1, 0, key="layer_dim")

    layer_labels = [f"L{i}" for i in range(len(states))]
    token_vectors = np.vstack([state[token_idx] for state in states])

    traj_df = pd.DataFrame(
        {
            "layer": layer_labels,
            "token_l2_norm": np.linalg.norm(token_vectors, axis=1),
            "tracked_dimension": token_vectors[:, dim_idx],
        }
    )
    st.line_chart(traj_df.set_index("layer"))

    base_vec = token_vectors[0]
    cosine = []
    for i in range(token_vectors.shape[0]):
        denom = np.linalg.norm(base_vec) * np.linalg.norm(token_vectors[i]) + 1e-9
        cosine.append(float(np.dot(base_vec, token_vectors[i]) / denom))
    sim_df = pd.DataFrame({"layer": layer_labels, "cosine_with_input": cosine})
    cosine_chart = (
        alt.Chart(sim_df)
        .mark_line(point=True, color="#D96C06")
        .encode(
            x=alt.X("layer:N", title="Layer"),
            y=alt.Y("cosine_with_input:Q", title="Cosine similarity with input"),
            tooltip=["layer", alt.Tooltip("cosine_with_input:Q", format=".4f")],
        )
        .properties(title="Context shift from initial embedding")
    )
    st.altair_chart(cosine_chart, use_container_width=True)

    st.caption("Tracked token representation heatmap across layers")
    render_matrix_heatmap(
        token_vectors,
        layer_labels,
        [f"d{i}" for i in range(d_model)],
        title="Token vector evolution",
        height=280,
    )