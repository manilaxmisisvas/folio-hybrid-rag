"""Inline chat and evidence controls."""
import html
import re

import streamlit as st

from guardrails import check


# Streamlit media URLs are local to one worker. Build the download in the
# signed-in browser so it needs no second request to the same worker.
export_chat = st.components.v2.component(
    "folio_export",
    html="""<a aria-label="Export conversation" title="Export conversation">
      <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor"
           stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round" aria-hidden="true">
        <path d="M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4"/>
      </svg></a>""",
    css="""a {display:grid;place-items:center;box-sizing:border-box;width:36px;height:36px;
              border:1px solid var(--st-border-color);border-radius:9px;color:var(--st-text-color)}
           a:hover {background:var(--st-secondary-background-color)}""",
    js="""export default function({parentElement, data}) {
        const link = parentElement.querySelector('a');
        const url = URL.createObjectURL(new Blob([data.content], {type:'application/json'}));
        link.href = url;
        link.download = data.filename;
        return () => URL.revokeObjectURL(url);
    }""",
)


copy_answer = st.components.v2.component(
    "folio_copy",
    html="""<button aria-label="Copy answer" title="Copy answer" type="button">
      <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor"
           stroke-width="1.8" stroke-linejoin="round">
        <rect x="8" y="8" width="13" height="13" rx="2"/>
        <path d="M15 5V4a1 1 0 0 0-1-1H4a1 1 0 0 0-1 1v10a1 1 0 0 0 1 1h1"/>
      </svg></button><span role="status"></span>""",
    css="""button {display:inline-grid;place-items:center;vertical-align:middle;
           width:34px;height:34px;border:0;border-radius:9px;background:none;
           color:var(--st-text-color);cursor:pointer}
           button:hover {background:var(--st-secondary-background-color)}
           span {font:12px var(--st-font);color:var(--st-text-color)}""",
    js="""export default function({parentElement, data}) {
        const button = parentElement.querySelector('button');
        const status = parentElement.querySelector('span');
        let timer;
        button.onclick = async () => {
            try {
                await navigator.clipboard.writeText(data);
                status.textContent = 'Copied';
            } catch {
                status.textContent = 'Allow clipboard access';
            }
            clearTimeout(timer);
            timer = setTimeout(() => status.textContent = '', 2400);
        };
        return () => clearTimeout(timer);
    }""",
)


def chat_row(db, chat, active, switch):
    cid = chat["id"]
    state = st.session_state
    with st.container(key=f"row{cid}", gap=None):
        with st.container(horizontal=True, gap=None, wrap=False, vertical_alignment="center"):
            label = chat["title"].replace("[", "［").replace("<", "＜")
            if st.button(label, key=f"open{cid}", width="stretch", wrap=False,
                         type="secondary" if active else "tertiary"):
                switch(cid)
            if st.button(":material/push_pin:", key=f"pin{cid}", help="Unpin chat" if chat["pinned"] else "Pin chat",
                         type="tertiary", width=32):
                db.update(cid, "pin")
                st.rerun()
            for action, icon, hint in (("edit", "edit", "Rename chat"), ("delete", "delete", "Delete chat")):
                if st.button(f":material/{icon}:", key=f"{action}{cid}", help=hint, type="tertiary", width=32):
                    state.row_action = None if state.get("row_action") == (action, cid) else (action, cid)
                    st.rerun()
        if state.get("row_action") == ("edit", cid):
            with st.form(f"rename{cid}", border=False):
                name = st.text_input("Chat title", value=chat["title"], max_chars=80,
                                     key=f"title{cid}", label_visibility="collapsed")
                with st.container(horizontal=True):
                    save = st.form_submit_button("Save", type="primary")
                    cancel = st.form_submit_button("Cancel")
                if save or cancel:
                    try:
                        if save:
                            db.update(cid, "rename", check(name, 80))
                        state.row_action = None
                        st.rerun()
                    except ValueError as exc:
                        st.warning(str(exc))
        elif state.get("row_action") == ("delete", cid):
            st.caption("Delete this chat and its saved sources?")
            with st.container(horizontal=True):
                if st.button("Delete", key=f"confirm{cid}", type="primary"):
                    db.update(cid, "delete")
                    state.row_action = None
                    if active:
                        switch()
                    st.rerun()
                if st.button("Cancel", key=f"cancel{cid}"):
                    state.row_action = None
                    st.rerun()


def response_actions(db, turn):
    tid = turn["id"]
    with st.container(horizontal=True, wrap=False, gap=None, vertical_alignment="center"):
        for vote, name, icon in [(1, "Like", "thumb_up"), (-1, "Dislike", "thumb_down")]:
            selected = turn["feedback"] == vote
            if st.button(f":material/{icon}:", key=f"{name.lower()}{tid}", width=36,
                         help=f"Remove {name.lower()}" if selected else name,
                         type="secondary" if selected else "tertiary"):
                db.rate(turn["chat"], tid, vote)
                st.rerun()
        copy_answer(data=turn["answer"], key=f"copy{tid}", width=180, height=36)


def sources(items, answer=None):
    cited = set(re.findall(r"\[(\d+)\]", answer or ""))
    if answer is not None and not cited:
        st.caption("No supporting passage was cited.")
        return
    for n, record in enumerate(items, 1):
        if answer is not None and str(n) not in cited:
            continue
        if record.get("origin") == "user":
            note = html.escape(record["body"])
            st.html(f'<div class="evidence"><strong>[{n}] You shared in this chat</strong>'
                    f'<blockquote>{note}</blockquote></div>')
            continue
        name = html.escape(record["name"])
        page = f" · p. {record['page']}" if name.lower().endswith(".pdf") else ""
        quotes = record.get("quotes") or [record["body"]]
        proof = "".join(f"<blockquote>{html.escape(q)}</blockquote>" for q in quotes)
        score = f" · Reranker score {record['score']}" if "score" in record else ""
        details = ""
        if record.get("quotes"):
            details = f"<details><summary>Full passage</summary><p>{html.escape(record['body'])}</p></details>"
        st.html(f"""<div class="evidence"><strong>[{n}] {name}{page}</strong>
                 <small>Passage {record['id']}{score}</small>{proof}{details}</div>""")
