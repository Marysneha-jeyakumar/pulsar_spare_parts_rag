"""Pulsar Spare Parts AI Assistant: local Streamlit chatbot.

Run:  streamlit run streamlit_app.py

Design rules
  * Every customer message is processed exactly once, in the branch where st.chat_input (or a
    one-shot queued button request) delivers it. Reruns only redraw stored messages, so they
    never repeat database searches or Claude requests.
  * st.session_state holds one conversation per browser session (messages, focused part, pending
    choices, Claude call counter, answering mode). Nothing is shared between sessions and nothing
    is written to disk.
  * Only the embedding model is cached across sessions (st.cache_resource): it is read-only.
  * All part facts shown here come from PostgreSQL records returned by the RAG pipeline.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from app import config
from app import diagrams as diagram_store
from app.chat_service import (
    MODE_ANTHROPIC,
    MODE_OFFLINE,
    LLMBudget,
    claude_key_configured,
    respond,
    respond_diagram,
)
from app.conversation import (
    AMBIGUOUS,
    ANSWER,
    CONFIRMED,
    ERROR,
    SUGGESTION,
    ChatReply,
    ConversationState,
    DiagramView,
    diagram_views,
)
from app.diagram_viewer import viewer_html
from app.retrieval import RetrievedPart

TITLE = "Pulsar Spare Parts AI Assistant"
OFFLINE_LABEL = "Offline (default, no API calls)"
CLAUDE_LABEL = "Claude (paid API)"
EXAMPLES = [
    "What is the front axle part number?",
    "What is the quantity of LAC00197?",
    "Find the oil seal",
    "Tell me about DH201079",
    "Show all front wheel assembly parts",
]
PAGE_SIZE = 5  # result cards shown first; "Show more" adds this many
LIST_ROWS = 10  # rows of an assembly listing shown first

# "auto": open on wide screens, collapsed on phones so the chat is not covered by the sidebar.
st.set_page_config(page_title=TITLE, layout="centered", initial_sidebar_state="auto")


# ------------------------------------------------------------------------------------------
# Resources shared by all sessions (read-only)
# ------------------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the search model (the first start can take a minute)...")
def warm_up() -> bool:
    from app.embeddings import warm_model

    warm_model()
    return True


@st.cache_data(ttl=600, show_spinner=False)
def catalogue_scope() -> str:
    """Catalogue scope line from the database (same for every user)."""
    try:
        from app.chat_service import build_pipeline
        from app.db import connect
        from app.llm_client import TemplateAnswerer

        with connect() as conn:
            return build_pipeline(conn, TemplateAnswerer()).info.scope
    except Exception:
        return ""


# ------------------------------------------------------------------------------------------
# Session state
# ------------------------------------------------------------------------------------------
def init_session() -> None:
    ss = st.session_state
    if "conv" in ss:
        return
    ss.conv = ConversationState()
    ss.messages = []  # [{"role": "user"|"assistant", "text": str, "reply": ChatReply | None}]
    ss.budget = LLMBudget()
    ss.pending_input = None  # one-shot request queued by a button
    ss.show_diagrams = False  # "Show diagrams with results": OFF by default
    ss.shown = {}  # reply id -> how many results are shown ("Show more")
    ss.zoom = None  # (image path, caption) for the zoom dialog, opened once
    configured_claude = config.LLM_PROVIDER == "anthropic" and claude_key_configured()
    ss.mode_choice = CLAUDE_LABEL if configured_claude else OFFLINE_LABEL
    ss.claude_ack = configured_claude  # explicit configuration counts as the customer's choice


def effective_mode() -> str:
    """Claude only when explicitly selected AND acknowledged AND a key exists; else offline."""
    ss = st.session_state
    if ss.mode_choice == CLAUDE_LABEL and ss.claude_ack and claude_key_configured():
        return MODE_ANTHROPIC
    return MODE_OFFLINE


def queue_input(text: str) -> None:
    st.session_state.pending_input = text


def queue_diagram(part_number: str, assembly_number: int) -> None:
    """'View diagram' on a card: one-shot request for that exact record's picture."""
    st.session_state.pending_input = ("diagram", part_number, assembly_number)


def open_zoom(path: str, caption: str) -> None:
    st.session_state.zoom = (path, caption)


@st.dialog("Catalogue diagram", width="large")
def zoom_dialog(path: str, caption: str) -> None:
    st.caption("Original picture from the catalogue PDF. Scroll or pinch to zoom, drag to move.")
    components.html(viewer_html(Path(path), caption, caption), height=640)


def reset_conversation() -> None:
    """New conversation: clear messages, focus and pending choices. The Claude call counter
    (and the chosen answering mode) are deliberately kept."""
    ss = st.session_state
    ss.conv.reset()
    ss.messages = []
    ss.pending_input = None
    ss.shown = {}


# ------------------------------------------------------------------------------------------
# Rendering
# ------------------------------------------------------------------------------------------
def esc(text: object) -> str:
    """Escape Markdown/LaTeX characters so catalogue text is shown literally."""
    out = str(text)
    for ch in ("\\", "*", "_", "`", "#", "[", "]", "$"):
        out = out.replace(ch, "\\" + ch)
    return out


def part_card(rec: RetrievedPart, index: int | None = None, highlight: tuple[str, ...] = (),
              key: str = "", choose: int = 0, choose_key: str = "") -> None:
    """One result: a title line and four short fields, all straight from the database record."""
    def line(label: str, value: object, name: str) -> str:
        return f"- {label}: " + (f":blue[**{esc(value)}**]" if name in highlight else esc(value))

    with st.container(border=True):
        prefix = f"{index}. " if index else ""
        st.markdown(f"**{prefix}{esc(rec.part_number)} \u2014 {esc(rec.description)}**")
        st.markdown("\n".join([
            line("Quantity", rec.quantity, "quantity"),
            line("PDF page", rec.source_pdf_page, "page"),
            line("Diagram callout", rec.diagram_reference, "diagram"),
            line("Assembly", rec.assembly_name, "assembly"),
        ]))
        has_diagram = bool(key) and diagram_store.diagram_for_record(rec) is not None
        if choose or has_diagram:
            cols = st.columns([1, 1, 1])
            if choose:
                cols[0].button(f"Choose {choose}", key=choose_key, on_click=queue_input, args=(str(choose),))
            if has_diagram:
                cols[1 if choose else 0].button("View diagram", key=f"diagram-{key}", on_click=queue_diagram,
                                                args=(rec.part_number, rec.assembly_number))


def render_diagram(view: DiagramView, key: str) -> None:
    st.image(view.path, caption=f"{view.assembly_name} · original catalogue {view.pages_text}",
             width="stretch")
    shown = view.parts[:6]
    listing = "; ".join(f"{pn}: callout {n}" for pn, _desc, n in shown)
    more = f" (+{len(view.parts) - len(shown)} more in the parts table)" if len(view.parts) > len(shown) else ""
    st.caption(f"Callouts from the parts table: {listing}{more}")
    st.button("Open zoomable viewer", key=f"zoom-{key}", on_click=open_zoom,
              args=(view.path, f"{view.assembly_name} · {view.pages_text}"))


def parts_table(records: list[RetrievedPart]) -> None:
    frame = pd.DataFrame([{
        "Part number": r.part_number, "Description": r.description, "Quantity": r.quantity,
        "PDF page": r.source_pdf_page, "Diagram callout": r.diagram_reference,
    } for r in records])
    st.dataframe(frame, hide_index=True, width="stretch")
    first = records[0]
    st.caption(f"{first.assembly_name}, assembly {first.assembly_number}")


_FACT_ORDER = ("quantity", "page", "part_number", "diagram", "description", "assembly")


def compact_facts(rec: RetrievedPart, highlight: tuple[str, ...]) -> str:
    """The asked facts only, straight from the database record."""
    facts = {
        "quantity": f"Required quantity: {rec.quantity}",
        "page": f"Original PDF page: {rec.source_pdf_page}",
        "part_number": f"Part number: {rec.part_number}",
        "diagram": f"Diagram callout: {rec.diagram_reference}",
        "description": f"{rec.part_number} — {rec.description}",
        "assembly": f"{rec.model_name} ({rec.model_code}) · {rec.assembly_name}, assembly {rec.assembly_number}",
    }
    asked = [a for a in _FACT_ORDER if a in highlight] or ["description"]
    return " · ".join(facts[a] for a in asked)


def source_line(rec: RetrievedPart) -> str:
    return (f"Source: original PDF page {rec.source_pdf_page} · diagram callout {rec.diagram_reference} · "
            f"{rec.assembly_name}, assembly {rec.assembly_number}")


def is_pending_reply(reply: ChatReply) -> bool:
    pending = st.session_state.conv.pending
    return pending is not None and pending.reply_id == reply.reply_id


def lines_md(text: str) -> str:
    return esc(text).replace("\n", "  \n")  # keep the lead's line break


def shown_count(reply: ChatReply, default: int) -> int:
    return st.session_state.shown.get(reply.reply_id, default)


def show_more(reply_id: int, current: int, step: int) -> None:
    st.session_state.shown[reply_id] = current + step


def more_button(reply: ChatReply, total: int, shown: int, step: int) -> None:
    if total > shown:
        st.button(f"Show more ({total - shown} more)", key=f"more-{reply.reply_id}",
                  on_click=show_more, args=(reply.reply_id, shown, step))


def render_reply(reply: ChatReply, interactive: bool) -> None:
    if reply.assumed_part:
        st.caption(f"Regarding part {reply.assumed_part}")
    if reply.kind == ERROR:
        st.error(reply.text)
        return
    if reply.text:
        st.markdown(lines_md(reply.text))
    if reply.bullets:
        bullet_md = "\n".join(f"- {esc(b)}" for b in reply.bullets)
        (st.warning if reply.kind == SUGGESTION else st.markdown)(bullet_md)
    if reply.notice:
        st.info(reply.notice)

    can_choose = interactive and is_pending_reply(reply)
    if reply.options:  # numbered non-part choices (assemblies)
        for i, label in enumerate(reply.options, 1):
            with st.container(border=True):
                st.markdown(f"**{i}.** {esc(label)}")
                if can_choose:
                    st.button(f"Choose {i}", key=f"choose-{reply.reply_id}-{i - 1}",
                              on_click=queue_input, args=(str(i),))

    records = reply.records
    if reply.compact and records:
        # Concise follow-up: the asked fact and its source, not the whole card again.
        st.markdown(f":blue[**{esc(compact_facts(records[0], reply.highlight))}**]")
        st.caption(source_line(records[0]))
    elif records and reply.debug.get("tier") == "assembly_listing":
        shown = shown_count(reply, LIST_ROWS)
        parts_table(records[:shown])
        more_button(reply, len(records), shown, LIST_ROWS)
    elif records:
        choosing = reply.kind in (AMBIGUOUS, SUGGESTION)
        numbered = choosing and len(records) > 1
        shown = shown_count(reply, PAGE_SIZE)
        for i, rec in enumerate(records[:shown], 1):
            part_card(rec, index=i if numbered else None, highlight=reply.highlight,
                      key=f"{reply.reply_id}-{i}", choose=i if (numbered and can_choose) else 0,
                      choose_key=f"choose-{reply.reply_id}-{i - 1}")
        more_button(reply, len(records), shown, PAGE_SIZE)
        if can_choose and reply.kind == SUGGESTION:
            if numbered:
                st.button("None of these", key=f"none-{reply.reply_id}", on_click=queue_input, args=("no",))
            else:
                yes, no, _ = st.columns([1, 1, 3])
                yes.button("Yes", key=f"yes-{reply.reply_id}", on_click=queue_input, args=("yes",))
                no.button("No", key=f"no-{reply.reply_id}", on_click=queue_input, args=("no",))

    # Diagrams: shown when the customer asked for them, or for confident answers while the
    # "Show diagrams with results" switch is on (default off). Original catalogue pictures only.
    views: list[DiagramView] = list(reply.diagrams)
    if not views and st.session_state.get("show_diagrams") and reply.kind in (ANSWER, CONFIRMED) and records:
        views = diagram_views(records)[0][:2]
    for i, view in enumerate(views):
        render_diagram(view, f"{reply.reply_id}-{i}")

    for caution in reply.cautions:
        st.info(caution)
    if reply.source_label:
        reason = f" ({reply.fallback_reason})" if reply.fallback_reason else ""
        st.caption(f"Answer source: {reply.source_label}{reason}")
    if config.CHAT_DEBUG and reply.debug:
        with st.expander("Technical details"):
            st.json(reply.debug)


def render_message(msg: dict, interactive: bool) -> None:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(esc(msg["text"]))
        else:
            render_reply(msg["reply"], interactive)


def render_sidebar() -> None:
    ss = st.session_state
    with st.sidebar:
        st.header("Assistant")
        st.button("New conversation", on_click=reset_conversation, width="stretch")
        st.divider()
        st.toggle("Show diagrams with results", key="show_diagrams",
                  help="Adds the original catalogue picture under confident answers. You can always ask "
                       "\"show its diagram\" or press View diagram on a card.")
        st.divider()
        st.subheader("Answering mode")
        st.radio("Answering mode", [OFFLINE_LABEL, CLAUDE_LABEL], key="mode_choice",
                 label_visibility="collapsed")
        if ss.mode_choice == CLAUDE_LABEL:
            st.checkbox("I understand this makes paid Claude API calls and sends my question and the "
                        "matching catalogue records to Anthropic.", key="claude_ack")
            if not claude_key_configured():
                st.warning("No Anthropic API key is configured, so answers stay offline.")
            elif not ss.claude_ack:
                st.warning("Claude is selected but NOT enabled yet: tick the box above to allow paid "
                           "calls. Until then answers stay offline.")
        mode = effective_mode()
        if mode == MODE_ANTHROPIC:
            st.success("Mode: Claude (paid). Answers are checked against the database.")
        else:
            st.success("Mode: Offline. No API calls are made.")
        budget: LLMBudget = ss.budget
        st.caption(f"Claude calls used this session: {budget.used} of {budget.limit}")
        if budget.exhausted:
            st.warning("Claude call limit reached. Answers are offline.")
        st.divider()
        st.caption("Conversations are kept only in this browser session and are not saved.")


# ------------------------------------------------------------------------------------------
# Page
# ------------------------------------------------------------------------------------------
def main() -> None:
    init_session()
    ss = st.session_state
    render_sidebar()

    st.title(TITLE)
    scope = catalogue_scope()
    st.caption(f"Catalogue: {scope}" if scope else "Ask about spare parts by name or part number.")

    try:
        warm_up()
    except Exception:
        st.error("The search model could not be loaded. Please check the installation and restart.")
        st.stop()

    # One-shot input: a queued button request or a typed message, delivered exactly once.
    typed = st.chat_input("Ask about a spare part, e.g. front axle or DJ151041", max_chars=500)
    queued, ss.pending_input = ss.pending_input, None
    diagram_click = queued if isinstance(queued, tuple) else None
    user_text = f"Show the diagram for {diagram_click[1]}" if diagram_click else (queued or typed)

    if ss.zoom:  # the zoom dialog opens once; closing it does not reopen it
        zoom, ss.zoom = ss.zoom, None
        zoom_dialog(*zoom)

    # While a new message is processed, older choice buttons are not drawn (they would be stale).
    for msg in ss.messages:
        render_message(msg, interactive=user_text is None)

    if not ss.messages and user_text is None:
        st.markdown("**Try an example**")
        for i, example in enumerate(EXAMPLES):
            st.button(example, key=f"example-{i}", on_click=queue_input, args=(example,))

    if user_text:
        user_msg = {"role": "user", "text": user_text, "reply": None}
        ss.messages.append(user_msg)
        render_message(user_msg, interactive=False)
        with st.chat_message("assistant"):
            with st.spinner("Searching the catalogue..."):
                if diagram_click:
                    reply = respond_diagram(ss.conv, diagram_click[1], diagram_click[2])
                else:
                    reply = respond(ss.conv, user_text, mode=effective_mode(), budget=ss.budget)
            assistant_msg = {"role": "assistant", "text": reply.text, "reply": reply}
            ss.messages.append(assistant_msg)
            render_reply(reply, interactive=True)


main()
