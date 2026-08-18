# ============================================================
# FILE: streamlit_app.py
# ============================================================
#
# Streamlit UI for:
# Local Audio Detection ReAct Agent
#
# Project architecture:
#
# Streamlit
#     ↓
# Audio Validation
#     ↓
# Preprocessing
#     ↓
# Chunking
#     ↓
# Initial Audio Analysis
#     ↓
# ChromaDB
#     ↓
# LangGraph ReAct Agent
#     ↓
# Ollama / qwen3:8b
#     ↓
# Context Retrieval / Re-analysis / Labeling
#     ↓
# Final JSON Report
#
# ============================================================

import json
import sys
import uuid
from pathlib import Path
from typing import Dict, Any

import streamlit as st


# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parent
)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(PROJECT_ROOT),
    )


# ============================================================
# PROJECT IMPORTS
# ============================================================

from src.audio.validator import (
    validate_audio,
)

from src.audio.preprocess import (
    preprocess_audio,
)

from src.audio.chunker import (
    chunk_audio,
)

from src.audio.analyzer import (
    analyze_audio_chunk,
)

from src.agent.graph import (
    AudioReActGraph,
)

from src.agent.ollama_reasoner import (
    OllamaReasoner,
)

from src.rag.store import (
    AudioRAGStore,
)


# ============================================================
# CONFIGURATION
# ============================================================

MAX_REACT_STEPS = 5

LOW_CONFIDENCE_THRESHOLD = 0.60

HIGH_CONFIDENCE_THRESHOLD = 0.80

OLLAMA_MODEL = "qwen3:8b"

OLLAMA_BASE_URL = (
    "http://localhost:11434"
)

OLLAMA_TIMEOUT = 90

OLLAMA_MAX_RETRIES = 2

CHUNK_SECONDS = 5.0

OVERLAP_SECONDS = 1.0

CONTEXT_RADIUS = 2


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title=(
        "Local Audio Detection "
        "ReAct Agent"
    ),
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }

    .subtitle {
        font-size: 1.05rem;
        opacity: 0.75;
        margin-bottom: 1.5rem;
    }

    .section-title {
        font-size: 1.45rem;
        font-weight: 650;
        margin-top: 1.5rem;
        margin-bottom: 0.8rem;
    }

    .pipeline-box {
        padding: 1rem;
        border: 1px solid rgba(128,128,128,0.25);
        border-radius: 12px;
        text-align: center;
        margin-bottom: 0.5rem;
    }

    .pipeline-arrow {
        text-align: center;
        font-size: 1.4rem;
        padding-top: 0.8rem;
    }

    .result-card {
        padding: 1rem;
        border: 1px solid rgba(128,128,128,0.25);
        border-radius: 12px;
        margin-bottom: 0.8rem;
    }

    .small-text {
        font-size: 0.85rem;
        opacity: 0.7;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# HEADER
# ============================================================

st.markdown(
    """
    <div class="main-title">
        🎧 Local Audio Detection ReAct Agent
    </div>

    <div class="subtitle">
        Fully local audio analysis using LangGraph,
        ChromaDB and Ollama.
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("⚙️ Agent Configuration")

    st.write(
        "Current configuration used by "
        "the audio agent."
    )

    st.divider()

    st.write(
        f"**Ollama model:** "
        f"`{OLLAMA_MODEL}`"
    )

    st.write(
        f"**Ollama URL:** "
        f"`{OLLAMA_BASE_URL}`"
    )

    st.write(
        f"**Max ReAct steps:** "
        f"`{MAX_REACT_STEPS}`"
    )

    st.write(
        f"**Chunk size:** "
        f"`{CHUNK_SECONDS:.1f}s`"
    )

    st.write(
        f"**Chunk overlap:** "
        f"`{OVERLAP_SECONDS:.1f}s`"
    )

    st.write(
        f"**Context radius:** "
        f"`{CONTEXT_RADIUS}`"
    )

    st.write(
        f"**Low confidence:** "
        f"`<{LOW_CONFIDENCE_THRESHOLD}`"
    )

    st.write(
        f"**High confidence:** "
        f"`≥{HIGH_CONFIDENCE_THRESHOLD}`"
    )

    st.divider()

    st.subheader(
        "Architecture"
    )

    st.caption(
        "Streamlit → Audio Analyzer → "
        "LangGraph → Ollama + ChromaDB → "
        "Final Report"
    )

    st.divider()

    st.caption(
        "All inference is intended to run "
        "locally."
    )


# ============================================================
# PIPELINE VISUALIZATION
# ============================================================

st.markdown(
    '<div class="section-title">'
    '🔄 Agent Pipeline'
    '</div>',
    unsafe_allow_html=True,
)

pipeline = [
    "📁 Upload Audio",
    "✅ Validate",
    "🎛️ Preprocess",
    "✂️ Chunk",
    "🔊 Initial Analysis",
    "🧠 LangGraph ReAct",
    "💾 ChromaDB",
    "📊 Final Report",
]

pipeline_columns = st.columns(
    len(pipeline)
)

for index, item in enumerate(
    pipeline
):

    with pipeline_columns[index]:

        st.markdown(
            f"""
            <div class="pipeline-box">
                {item}
            </div>
            """,
            unsafe_allow_html=True,
        )


# ============================================================
# AUDIO UPLOAD
# ============================================================

st.markdown(
    '<div class="section-title">'
    '📤 Upload Audio'
    '</div>',
    unsafe_allow_html=True,
)

uploaded_file = st.file_uploader(
    "Upload a WAV audio file",
    type=[
        "wav",
    ],
    help=(
        "Upload a WAV file for the "
        "local audio ReAct agent."
    ),
)


# ============================================================
# SHOW AUDIO PLAYER
# ============================================================

if uploaded_file is not None:

    st.audio(
        uploaded_file,
        format="audio/wav",
    )

    st.success(
        f"Audio loaded: "
        f"`{uploaded_file.name}`"
    )


# ============================================================
# SESSION STATE
# ============================================================

if "final_state" not in st.session_state:

    st.session_state.final_state = None


if "report_path" not in st.session_state:

    st.session_state.report_path = None


if "audio_file_id" not in st.session_state:

    st.session_state.audio_file_id = None


# ============================================================
# RUN BUTTON
# ============================================================

run_button = st.button(
    "▶️ Run Local Audio Agent",
    type="primary",
    use_container_width=True,
)


# ============================================================
# MAIN EXECUTION
# ============================================================

if run_button:

    if uploaded_file is None:

        st.error(
            "Please upload a WAV file first."
        )

        st.stop()

    # --------------------------------------------------------
    # CREATE AUDIO ID
    # --------------------------------------------------------

    audio_file_id = (
        f"audio_"
        f"{uuid.uuid4().hex[:10]}"
    )

    st.session_state.audio_file_id = (
        audio_file_id
    )

    # --------------------------------------------------------
    # SAVE UPLOADED FILE
    # --------------------------------------------------------

    upload_directory = (
        PROJECT_ROOT
        / "data"
        / "streamlit_uploads"
    )

    upload_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    original_audio_path = (
        upload_directory
        / (
            f"{audio_file_id}_"
            f"{uploaded_file.name}"
        )
    )

    try:

        with open(
            original_audio_path,
            "wb",
        ) as file:

            file.write(
                uploaded_file.getbuffer()
            )

    except Exception as exc:

        st.error(
            "Could not save uploaded "
            "audio file."
        )

        st.exception(exc)

        st.stop()

    # --------------------------------------------------------
    # PROGRESS
    # --------------------------------------------------------

    progress = st.progress(
        0
    )

    status_box = st.empty()

    # ========================================================
    # STEP 1 — VALIDATE
    # ========================================================

    status_box.info(
        "🔎 Step 1/5 — Validating audio..."
    )

    try:

        validation = (
            validate_audio(
                str(
                    original_audio_path
                )
            )
        )

    except Exception as exc:

        progress.empty()

        status_box.error(
            "Audio validation failed."
        )

        st.exception(exc)

        st.stop()

    duration = float(
        validation.get(
            "duration",
            0.0,
        )
    )

    progress.progress(
        10
    )

    st.success(
        f"Audio validated successfully — "
        f"{duration:.2f} seconds"
    )

    # ========================================================
    # STEP 1 — PREPROCESS
    # ========================================================

    status_box.info(
        "🎛️ Step 1/5 — Preprocessing "
        "audio..."
    )

    processed_directory = (
        PROJECT_ROOT
        / "data"
        / "processed_audio"
    )

    processed_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    processed_audio_path = (
        processed_directory
        / (
            f"{audio_file_id}.wav"
        )
    )

    try:

        preprocess_audio(
            input_path=str(
                original_audio_path
            ),
            output_path=str(
                processed_audio_path
            ),
        )

    except Exception as exc:

        progress.empty()

        status_box.error(
            "Audio preprocessing failed."
        )

        st.exception(exc)

        st.stop()

    progress.progress(
        20
    )

    st.success(
        "Audio preprocessed → "
        "mono / 16kHz WAV"
    )

    # ========================================================
    # STEP 2 — CHUNK
    # ========================================================

    status_box.info(
        "✂️ Step 2/5 — Creating audio chunks..."
    )

    chunk_directory = (
        PROJECT_ROOT
        / "data"
        / "audio_chunks"
        / audio_file_id
    )

    chunk_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    try:

        chunks = chunk_audio(
            wav_path=str(
                processed_audio_path
            ),
            output_dir=str(
                chunk_directory
            ),
            chunk_seconds=(
                CHUNK_SECONDS
            ),
            overlap_seconds=(
                OVERLAP_SECONDS
            ),
        )

    except Exception as exc:

        progress.empty()

        status_box.error(
            "Audio chunking failed."
        )

        st.exception(exc)

        st.stop()

    if not chunks:

        progress.empty()

        st.error(
            "No audio chunks were created."
        )

        st.stop()

    progress.progress(
        30
    )

    st.success(
        f"Created {len(chunks)} chunks "
        f"using {CHUNK_SECONDS:.1f}s windows "
        f"with {OVERLAP_SECONDS:.1f}s overlap."
    )

    # ========================================================
    # CHUNK TABLE
    # ========================================================

    with st.expander(
        "🧩 View Generated Chunks",
        expanded=False,
    ):

        chunk_rows = []

        for chunk in chunks:

            chunk_rows.append(
                {
                    "Chunk ID": chunk.get(
                        "chunk_id"
                    ),
                    "Index": chunk.get(
                        "chunk_index"
                    ),
                    "Start (s)": round(
                        float(
                            chunk.get(
                                "start_timestamp",
                                0.0,
                            )
                        ),
                        2,
                    ),
                    "End (s)": round(
                        float(
                            chunk.get(
                                "end_timestamp",
                                0.0,
                            )
                        ),
                        2,
                    ),
                }
            )

        st.dataframe(
            chunk_rows,
            use_container_width=True,
        )

    # ========================================================
    # STEP 2.5 — INITIAL ANALYSIS
    # ========================================================

    status_box.info(
        "🔊 Step 2/5 — Performing initial "
        "audio analysis..."
    )

    precomputed_analyses: Dict[
        str,
        Dict[str, Any],
    ] = {}

    analysis_placeholder = st.empty()

    try:

        for index, chunk in enumerate(
            chunks,
            start=1,
        ):

            chunk_id = str(
                chunk[
                    "chunk_id"
                ]
            )

            analysis = (
                analyze_audio_chunk(
                    chunk[
                        "storage_path"
                    ]
                )
            )

            precomputed_analyses[
                chunk_id
            ] = analysis

            analysis_placeholder.info(
                f"🔊 Initial analysis: "
                f"{index}/{len(chunks)} — "
                f"{analysis.get('event', 'OTHER')} "
                f"("
                f"{float(analysis.get('confidence', 0.0)):.3f}"
                f")"
            )

    except Exception as exc:

        progress.empty()

        status_box.error(
            "Initial audio analysis failed."
        )

        st.exception(exc)

        st.stop()

    analysis_placeholder.success(
        "Initial analysis completed."
    )

    progress.progress(
        45
    )

    # ========================================================
    # INITIAL ANALYSIS TABLE
    # ========================================================

    with st.expander(
        "🔊 View Initial Audio Analysis",
        expanded=False,
    ):

        initial_rows = []

        for chunk in chunks:

            chunk_id = str(
                chunk[
                    "chunk_id"
                ]
            )

            analysis = (
                precomputed_analyses.get(
                    chunk_id,
                    {},
                )
            )

            initial_rows.append(
                {
                    "Chunk": chunk_id,
                    "Event": analysis.get(
                        "event",
                        "OTHER",
                    ),
                    "Confidence": round(
                        float(
                            analysis.get(
                                "confidence",
                                0.0,
                            )
                        ),
                        3,
                    ),
                }
            )

        st.dataframe(
            initial_rows,
            use_container_width=True,
        )

    # ========================================================
    # STEP 3 — CHROMADB
    # ========================================================

    status_box.info(
        "💾 Step 3/5 — Initializing "
        "ChromaDB..."
    )

    try:

        rag_store = AudioRAGStore()

    except Exception as exc:

        progress.empty()

        status_box.error(
            "ChromaDB initialization failed."
        )

        st.exception(exc)

        st.stop()

    progress.progress(
        55
    )

    st.success(
        "ChromaDB initialized successfully."
    )

    # ========================================================
    # STEP 4 — OLLAMA
    # ========================================================

    status_box.info(
        "🧠 Step 4/5 — Initializing "
        "local Ollama reasoner..."
    )

    reasoner = (
        OllamaReasoner(
            model=OLLAMA_MODEL,
            base_url=OLLAMA_BASE_URL,
            timeout=OLLAMA_TIMEOUT,
            max_retries=(
                OLLAMA_MAX_RETRIES
            ),
        )
    )

    # ========================================================
    # LANGGRAPH AGENT
    # ========================================================

    status_box.info(
        "🧠 Step 4/5 — Starting "
        "LangGraph ReAct agent..."
    )

    try:

        agent = (
            AudioReActGraph(
                rag_store=rag_store,
                reasoner=reasoner,
                low_confidence_threshold=(
                    LOW_CONFIDENCE_THRESHOLD
                ),
                high_confidence_threshold=(
                    HIGH_CONFIDENCE_THRESHOLD
                ),
                max_react_steps=(
                    MAX_REACT_STEPS
                ),
                context_radius=(
                    CONTEXT_RADIUS
                ),
            )
        )

    except Exception as exc:

        progress.empty()

        status_box.error(
            "Could not initialize "
            "LangGraph agent."
        )

        st.exception(exc)

        st.stop()

    # ========================================================
    # RUN AGENT
    # ========================================================

    try:

        final_state = agent.run(
            audio_file_id=(
                audio_file_id
            ),
            source_file=str(
                original_audio_path
            ),
            chunks=chunks,
            precomputed_analyses=(
                precomputed_analyses
            ),
        )

    except Exception as exc:

        progress.empty()

        status_box.error(
            "LangGraph execution failed."
        )

        st.exception(exc)

        st.stop()

    progress.progress(
        90
    )

    status_box.info(
        "📊 Step 5/5 — Preparing final "
        "report..."
    )

    # ========================================================
    # GENERATE REPORT
    # ========================================================

    report_directory = (
        PROJECT_ROOT
        / "data"
        / "audio_reports"
    )

    report_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path = (
        report_directory
        / (
            f"{audio_file_id}"
            "_streamlit_report.json"
        )
    )

    results = final_state.get(
        "report_results",
        [],
    )

    review_count = sum(
        1
        for result in results
        if bool(
            result.get(
                "review_required",
                False,
            )
        )
    )

    context_count = sum(
        1
        for result in results
        if bool(
            result.get(
                "context_used",
                False,
            )
        )
    )

    reanalysis_count = sum(
        1
        for result in results
        if bool(
            result.get(
                "reanalyzed",
                False,
            )
        )
    )

    label_summary = {}

    for result in results:

        label = str(
            result.get(
                "assigned_label",
                "OTHER",
            )
        )

        label_summary[label] = (
            label_summary.get(
                label,
                0,
            )
            + 1
        )

    report = {
        "project": (
            "Local Audio Detection "
            "ReAct Agent"
        ),
        "audio_file_id": (
            audio_file_id
        ),
        "source_file": str(
            original_audio_path
        ),
        "configuration": {
            "max_react_steps": (
                MAX_REACT_STEPS
            ),
            "low_confidence_threshold": (
                LOW_CONFIDENCE_THRESHOLD
            ),
            "high_confidence_threshold": (
                HIGH_CONFIDENCE_THRESHOLD
            ),
            "ollama_model": (
                OLLAMA_MODEL
            ),
            "ollama_timeout": (
                OLLAMA_TIMEOUT
            ),
            "ollama_max_retries": (
                OLLAMA_MAX_RETRIES
            ),
            "chunk_seconds": (
                CHUNK_SECONDS
            ),
            "overlap_seconds": (
                OVERLAP_SECONDS
            ),
            "context_radius": (
                CONTEXT_RADIUS
            ),
        },
        "chunks_processed": (
            len(results)
        ),
        "review_required": (
            review_count
        ),
        "chunks_with_context": (
            context_count
        ),
        "chunks_reanalyzed": (
            reanalysis_count
        ),
        "label_summary": (
            label_summary
        ),
        "results": results,
    }

    try:

        with open(
            report_path,
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                report,
                file,
                indent=2,
                ensure_ascii=False,
            )

    except Exception as exc:

        progress.empty()

        status_box.error(
            "Could not generate report."
        )

        st.exception(exc)

        st.stop()

    progress.progress(
        100
    )

    status_box.success(
        "✅ Pipeline completed successfully."
    )

    st.session_state.final_state = (
        final_state
    )

    st.session_state.report_path = (
        report_path
    )


# ============================================================
# RESULTS
# ============================================================

if (
    st.session_state.final_state
    is not None
):

    final_state = (
        st.session_state.final_state
    )

    results = (
        final_state.get(
            "report_results",
            [],
        )
    )

    st.divider()

    st.markdown(
        '<div class="section-title">'
        '📊 Final Agent Results'
        '</div>',
        unsafe_allow_html=True,
    )

    # ========================================================
    # METRICS
    # ========================================================

    total_chunks = len(
        results
    )

    review_count = sum(
        1
        for result in results
        if result.get(
            "review_required",
            False,
        )
    )

    context_count = sum(
        1
        for result in results
        if result.get(
            "context_used",
            False,
        )
    )

    reanalysis_count = sum(
        1
        for result in results
        if result.get(
            "reanalyzed",
            False,
        )
    )

    col1, col2, col3, col4 = (
        st.columns(4)
    )

    with col1:

        st.metric(
            "Chunks Processed",
            total_chunks,
        )

    with col2:

        st.metric(
            "Context Used",
            context_count,
        )

    with col3:

        st.metric(
            "Re-analyzed",
            reanalysis_count,
        )

    with col4:

        st.metric(
            "Review Required",
            review_count,
        )

    # ========================================================
    # LABEL SUMMARY
    # ========================================================

    st.markdown(
        '<div class="section-title">'
        '🏷️ Label Summary'
        '</div>',
        unsafe_allow_html=True,
    )

    label_summary = {}

    for result in results:

        label = str(
            result.get(
                "assigned_label",
                "OTHER",
            )
        )

        label_summary[label] = (
            label_summary.get(
                label,
                0,
            )
            + 1
        )

    if label_summary:

        label_columns = st.columns(
            min(
                4,
                len(label_summary),
            )
        )

        for index, (
            label,
            count,
        ) in enumerate(
            sorted(
                label_summary.items()
            )
        ):

            with label_columns[
                index
                % len(label_columns)
            ]:

                st.metric(
                    label,
                    count,
                )

    # ========================================================
    # CHUNK RESULTS TABLE
    # ========================================================

    st.markdown(
        '<div class="section-title">'
        '🎧 Chunk-by-Chunk Decisions'
        '</div>',
        unsafe_allow_html=True,
    )

    table_rows = []

    for result in results:

        table_rows.append(
            {
                "Chunk": result.get(
                    "chunk_id",
                    "",
                ),
                "Time": (
                    f"{float(result.get('start_timestamp', 0.0)):.1f}"
                    f" – "
                    f"{float(result.get('end_timestamp', 0.0)):.1f}s"
                ),
                "Event": result.get(
                    "final_event",
                    "OTHER",
                ),
                "Label": result.get(
                    "assigned_label",
                    "OTHER",
                ),
                "Confidence": round(
                    float(
                        result.get(
                            "confidence_score",
                            0.0,
                        )
                    ),
                    3,
                ),
                "Context": (
                    "Yes"
                    if result.get(
                        "context_used",
                        False,
                    )
                    else "No"
                ),
                "Re-analyzed": (
                    "Yes"
                    if result.get(
                        "reanalyzed",
                        False,
                    )
                    else "No"
                ),
                "Review": (
                    "YES"
                    if result.get(
                        "review_required",
                        False,
                    )
                    else "No"
                ),
                "ReAct Steps": result.get(
                    "react_steps",
                    0,
                ),
            }
        )

    st.dataframe(
        table_rows,
        use_container_width=True,
        hide_index=True,
    )

    # ========================================================
    # DETAILED CHUNK ANALYSIS
    # ========================================================

    st.markdown(
        '<div class="section-title">'
        '🔍 Detailed Agent Reasoning'
        '</div>',
        unsafe_allow_html=True,
    )

    for index, result in enumerate(
        results,
        start=1,
    ):

        chunk_id = result.get(
            "chunk_id",
            f"Chunk {index}",
        )

        label = result.get(
            "assigned_label",
            "OTHER",
        )

        confidence = float(
            result.get(
                "confidence_score",
                0.0,
            )
        )

        review = bool(
            result.get(
                "review_required",
                False,
            )
        )

        title = (
            f"Chunk {index}: "
            f"{chunk_id} — "
            f"{label} — "
            f"{confidence:.3f}"
        )

        if review:

            title += " ⚠️ REVIEW"

        with st.expander(
            title,
            expanded=False,
        ):

            # ------------------------------------------------
            # BASIC INFORMATION
            # ------------------------------------------------

            c1, c2, c3 = st.columns(
                3
            )

            with c1:

                st.write(
                    "**Detected event**"
                )

                st.write(
                    result.get(
                        "detected_event",
                        "OTHER",
                    )
                )

            with c2:

                st.write(
                    "**Final event**"
                )

                st.write(
                    result.get(
                        "final_event",
                        "OTHER",
                    )
                )

            with c3:

                st.write(
                    "**Confidence**"
                )

                st.write(
                    f"{confidence:.3f}"
                )

            # ------------------------------------------------
            # TIMESTAMP
            # ------------------------------------------------

            st.write(
                "**Timestamp**"
            )

            st.write(
                f"{float(result.get('start_timestamp', 0.0)):.2f}s "
                f"→ "
                f"{float(result.get('end_timestamp', 0.0)):.2f}s"
            )

            # ------------------------------------------------
            # REACT ACTIONS
            # ------------------------------------------------

            st.write(
                "**ReAct action history**"
            )

            action_history = (
                result.get(
                    "action_history",
                    [],
                )
            )

            if action_history:

                st.code(
                    " → ".join(
                        str(action)
                        for action
                        in action_history
                    ),
                    language="text",
                )

            else:

                st.write(
                    "No actions recorded."
                )

            # ------------------------------------------------
            # REASONING
            # ------------------------------------------------

            st.write(
                "**Agent reasoning**"
            )

            reasoning = result.get(
                "reasoning",
                "",
            )

            if reasoning:

                st.info(
                    reasoning
                )

            else:

                st.write(
                    "No reasoning text returned."
                )

            # ------------------------------------------------
            # CONTEXT
            # ------------------------------------------------

            st.write(
                "**Context retrieval**"
            )

            context_used = bool(
                result.get(
                    "context_used",
                    False,
                )
            )

            if context_used:

                st.success(
                    "Context was used."
                )

                context = (
                    result.get(
                        "context_observations",
                        [],
                    )
                    or []
                )

                if context:

                    context_rows = []

                    for item in context:

                        context_rows.append(
                            {
                                "Chunk": item.get(
                                    "chunk_id",
                                    "",
                                ),
                                "Event": item.get(
                                    "event",
                                    "OTHER",
                                ),
                                "Confidence": round(
                                    float(
                                        item.get(
                                            "confidence",
                                            0.0,
                                        )
                                    ),
                                    3,
                                ),
                                "Status": item.get(
                                    "processing_status",
                                    "UNKNOWN",
                                ),
                            }
                        )

                    st.dataframe(
                        context_rows,
                        use_container_width=True,
                        hide_index=True,
                    )

                else:

                    st.write(
                        "No eligible context "
                        "observations were returned."
                    )

            else:

                st.write(
                    "Context was not used."
                )

            # ------------------------------------------------
            # RE-ANALYSIS
            # ------------------------------------------------

            st.write(
                "**Independent second-pass "
                "analysis**"
            )

            reanalyzed = bool(
                result.get(
                    "reanalyzed",
                    False,
                )
            )

            if reanalyzed:

                st.success(
                    "Independent re-analysis "
                    "was performed."
                )

                comparison = (
                    result.get(
                        "reanalysis_comparison",
                        {},
                    )
                    or {}
                )

                if comparison:

                    st.json(
                        comparison
                    )

            else:

                st.write(
                    "Independent re-analysis "
                    "was not required."
                )

            # ------------------------------------------------
            # REVIEW
            # ------------------------------------------------

            if review:

                st.warning(
                    "⚠️ This chunk requires "
                    "review. The agent did not "
                    "establish sufficient evidence "
                    "for an unrestricted automatic "
                    "decision."
                )

            else:

                st.success(
                    "✅ Chunk completed without "
                    "review requirement."
                )

            # ------------------------------------------------
            # FULL RESULT
            # ------------------------------------------------

            with st.expander(
                "View raw chunk result"
            ):

                st.json(
                    result
                )

    # ========================================================
    # FULL JSON REPORT
    # ========================================================

    st.markdown(
        '<div class="section-title">'
        '📄 Final JSON Report'
        '</div>',
        unsafe_allow_html=True,
    )

    report_data = {
        "audio_file_id": (
            st.session_state.audio_file_id
        ),
        "chunks_processed": (
            total_chunks
        ),
        "review_required": (
            review_count
        ),
        "chunks_with_context": (
            context_count
        ),
        "chunks_reanalyzed": (
            reanalysis_count
        ),
        "label_summary": (
            label_summary
        ),
        "results": results,
    }

    st.json(
        report_data
    )

    # ========================================================
    # DOWNLOAD REPORT
    # ========================================================

    report_json = json.dumps(
        report_data,
        indent=2,
        ensure_ascii=False,
    )

    st.download_button(
        label="⬇️ Download JSON Report",
        data=report_json,
        file_name=(
            f"{st.session_state.audio_file_id}"
            "_report.json"
        ),
        mime="application/json",
        use_container_width=True,
    )

    # ========================================================
    # FINAL STATUS
    # ========================================================

    st.divider()

    st.success(
        "🎉 Audio processing completed. "
        "The complete local agent pipeline "
        "has finished."
    )

else:

    # ========================================================
    # BEFORE EXECUTION
    # ========================================================

    st.info(
        "Upload a WAV file and click "
        "**Run Local Audio Agent** to "
        "start the pipeline."
    )

    st.markdown(
        """
        ### What will happen?

        **1. Validate**

        The uploaded WAV file is checked before
        processing.

        **2. Preprocess**

        The audio is converted into the format
        expected by the analyzer.

        **3. Chunk**

        The recording is divided into overlapping
        5-second windows.

        **4. Initial analysis**

        Every chunk receives an initial structured
        audio analysis.

        **5. LangGraph**

        The LangGraph controller processes each
        chunk through the ReAct workflow.

        **6. Ollama**

        The local `qwen3:8b` model provides
        reasoning about the available evidence.

        **7. ChromaDB**

        Previously stored eligible observations
        can be retrieved as contextual evidence.

        **8. Re-analysis**

        Low-confidence or ambiguous cases can
        receive an independent second analysis.

        **9. Label**

        The chunk receives a controlled final label.

        **10. Report**

        The agent produces a structured JSON
        report containing the decisions and
        evidence.
        """
    )