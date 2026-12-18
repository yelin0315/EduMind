# ==============================================================================
# app.py — EduMind 스스로 학습 에이전트 Streamlit UI
# 실행: streamlit run app.py
#
# 원본 코드 8장(input() 메뉴)을 웹 화면으로 바꾼 파일입니다.
# 에이전트 로직(LangGraph · PydanticAI · RAG · ChromaDB)은 edumind_core.py를 그대로 호출합니다.
#   - 사이드바: 이전 세션 이어하기 / 저장된 PDF로 새 세션 / 새 PDF 업로드
#   - 탭: 요약 노트 · PDF 질문 · 10문제 풀기 · 학습 처방 · 성장 기록
# ==============================================================================
import asyncio
import unicodedata
import uuid
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="EduMind · 스스로 학습 에이전트", page_icon="🎓", layout="wide")


# ------------------------------------------------------------------------------
# 0. 공통 스타일 (발표 자료와 같은 남색 · 민트 · 앰버 팔레트)
# ------------------------------------------------------------------------------
st.markdown(
    """
    <style>
    :root { --ink:#101C2E; --ink2:#1A2B44; --teal:#2DD4BF; --teal-deep:#0B7A70; --amber:#F2B544; --paper:#F5F3EC; }
    .block-container { padding-top: 4.5rem; max-width: 1200px; }
    header[data-testid="stHeader"] { background: transparent; }
    .em-hero { background: var(--ink); color: var(--paper); border-radius: 18px; padding: 26px 32px; margin-bottom: 18px; }
    .em-hero h1 { color: var(--paper); font-size: 2rem; margin: 0 0 6px 0; }
    .em-hero p { color: #B9C4D4; margin: 0; }
    .em-eyebrow { color: var(--teal); font-size: .85rem; letter-spacing: 2px; font-weight: 600; margin-bottom: 6px; }
    .em-chip { display:inline-block; padding: 2px 12px; border-radius: 999px; background: var(--teal-deep); color: var(--paper);
               font-size: .8rem; margin-right: 6px; }
    .em-chip.amber { background: var(--amber); color: var(--ink); }
    .em-card { border: 1.5px solid #CBC6B6; background: #FBFAF6; border-radius: 14px; padding: 16px 20px; margin-bottom: 12px; }
    .em-q { font-weight: 700; color: var(--ink); margin-bottom: 4px; }
    .em-tag { color: var(--teal-deep); font-size: .8rem; }
    section[data-testid="stSidebar"] .stButton button { background: var(--teal-deep); color: var(--paper); border: none; font-weight: 700; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------------------
# 1. 에이전트 코어 로드 (bge-m3 모델 · ChromaDB · LangGraph 앱을 한 번만 로드)
# ------------------------------------------------------------------------------
def ensure_event_loop() -> None:
    """Streamlit 스레드에 이벤트 루프가 없으면 만들어 PydanticAI run_sync가 동작하게 함"""
    try:
        asyncio.get_event_loop()
    except RuntimeError:
        asyncio.set_event_loop(asyncio.new_event_loop())


@st.cache_resource(show_spinner="🔧 bge-m3 임베딩 모델 · ChromaDB · LangGraph 에이전트를 불러오는 중입니다...")
def load_core():
    ensure_event_loop()
    import edumind_core  # noqa: WPS433 (무거운 모듈이라 캐시 안에서 import)
    return edumind_core


try:
    core = load_core()
except Exception as exc:  # 모델 · DB · API 키 문제를 화면에 바로 안내
    st.error(f"에이전트를 불러오지 못했습니다: {exc}")
    st.info(
        "확인할 것: ① `.env`에 OPENAI_API_KEY · TAVILY_API_KEY  ② `EDUMIND_DATA_DIR/chroma_kmooc_db` 폴더  "
        "③ `pip install -r requirements.txt`"
    )
    st.stop()


def run_agent(payload: dict) -> dict:
    """LangGraph 앱을 현재 세션(thread_id)으로 실행"""
    ensure_event_loop()
    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    return core.study_app.invoke(payload, config=config)


def get_values() -> dict:
    """SqliteSaver에 저장된 현재 세션 상태"""
    if not st.session_state.get("thread_id"):
        return {}
    snap = core.study_app.get_state({"configurable": {"thread_id": st.session_state.thread_id}})
    return snap.values if snap else {}


# ------------------------------------------------------------------------------
# 2. 화면 상태 초기화
# ------------------------------------------------------------------------------
defaults = {
    "thread_id": None,      # LangGraph 세션 ID
    "pdf_path": None,
    "chat": {},             # thread_id → [(role, markdown)]
    "last_grading": {},     # thread_id → 최근 채점 결과 markdown
    "quiz_round": 0,        # 새 문제를 낼 때마다 라디오 버튼 초기화용
}
for k, v in defaults.items():
    st.session_state.setdefault(k, v)


def start_session(thread_id: str, pdf_path: Path, resumed: bool) -> None:
    st.session_state.thread_id = thread_id
    st.session_state.pdf_path = str(pdf_path)
    st.session_state.quiz_round += 1
    if not resumed:
        with st.status(f"🚀 1단계 자동 실행: '{pdf_path.name}' 핵심 개념 요약 노트를 만드는 중...", expanded=True) as status:
            st.write("PDF → Markdown 변환 · 제목 기준 청킹 · FAISS RAG 구축")
            st.write("PydanticAI 요약 에이전트가 구간별 핵심 개념을 정리합니다 (수십 초~수 분 소요)")
            run_agent({"mode": "summarize", "pdf_path": str(pdf_path)})
            status.update(label="✅ 요약 노트 생성 완료", state="complete")


# ------------------------------------------------------------------------------
# 3. 사이드바: 학습 자료 불러오기 (원본 select_or_upload_source를 화면으로)
# ------------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🎓 EduMind")
    st.caption("AI 시대의 똑똑한 공부법, 스스로 학습 에이전트")
    st.divider()

    sessions = core.list_saved_sessions(core.study_app, core.checkpoint_conn)
    saved_pdfs = sorted(core.UPLOAD_DIR.glob("*.pdf"), key=lambda p: p.stat().st_mtime, reverse=True)

    source = st.radio(
        "학습 자료 불러오기",
        ["♻️ 이전 세션 이어하기", "📂 저장된 PDF로 새 세션", "📤 새 PDF 업로드"],
        index=0 if sessions else (1 if saved_pdfs else 2),
    )

    if source.startswith("♻️"):
        if not sessions:
            st.info("저장된 학습 세션이 아직 없습니다.")
        else:
            labels = [
                f"{s['pdf_name']} · 응시 {s['attempt_count']}회 · 최근 {s['last_score']}" for s in sessions
            ]
            pick = st.selectbox("세션 선택", range(len(sessions)), format_func=lambda i: labels[i])
            if st.button("이어서 학습하기", use_container_width=True):
                s = sessions[pick]
                pdf = core.UPLOAD_DIR / s["pdf_name"]
                if not pdf.exists():
                    st.error(f"원본 PDF가 없습니다: {pdf}. 새로 업로드해 주세요.")
                else:
                    start_session(s["thread_id"], pdf, resumed=True)
                    st.rerun()

    elif source.startswith("📂"):
        if not saved_pdfs:
            st.info("저장된 PDF가 없습니다. 새로 업로드해 주세요.")
        else:
            pick = st.selectbox("PDF 선택", saved_pdfs, format_func=lambda p: p.name)
            if st.button("새 세션 시작", use_container_width=True):
                start_session(f"session_{uuid.uuid4().hex[:8]}", pick, resumed=False)
                st.rerun()

    else:
        up = st.file_uploader("PDF 파일 선택", type=["pdf"])
        if up is not None and st.button("업로드하고 시작", use_container_width=True):
            clean_name = unicodedata.normalize("NFC", up.name)
            saved_path = core.UPLOAD_DIR / clean_name
            saved_path.write_bytes(up.getbuffer())
            start_session(f"session_{uuid.uuid4().hex[:8]}", saved_path, resumed=False)
            st.rerun()

    vals_sidebar = get_values()
    if vals_sidebar.get("summary_markdown"):
        st.divider()
        hist = vals_sidebar.get("quiz_history") or []
        st.markdown("**현재 세션**")
        st.caption(f"📄 {Path(str(vals_sidebar.get('pdf_path', ''))).name}")
        st.caption(f"🏷️ {vals_sidebar.get('document_subject', '')}")
        c1, c2 = st.columns(2)
        c1.metric("응시", f"{len(hist)}회")
        c2.metric("최근 점수", f"{hist[-1]['total_score']}점" if hist else "-")
        if st.button("세션 닫기", use_container_width=True):
            st.session_state.thread_id = None
            st.rerun()


# ------------------------------------------------------------------------------
# 4. 메인 화면
# ------------------------------------------------------------------------------
vals = get_values()

if not vals.get("summary_markdown"):
    st.markdown(
        """
        <div class="em-hero">
          <div class="em-eyebrow">LANGGRAPH · PYDANTICAI · RAG · CHROMADB</div>
          <h1>AI를 커닝 도구가 아닌 1:1 러닝메이트로</h1>
          <p>왼쪽에서 PDF를 올리거나 이전 세션을 고르면, 요약 노트부터 문제 풀이 · 약점 보완 · K-MOOC 강좌 추천 · 7일 처방까지 이어집니다.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c1, c2, c3 = st.columns(3)
    c1.markdown("<div class='em-card'><span class='em-chip'>근거</span><br><b>원문에 있는 내용만</b><br>PDF 인용 · 출처 URL 표시</div>", unsafe_allow_html=True)
    c2.markdown("<div class='em-card'><span class='em-chip'>반복</span><br><b>약점 중심 재출제</b><br>회차별 극복 · 잔존 약점 추적</div>", unsafe_allow_html=True)
    c3.markdown("<div class='em-card'><span class='em-chip'>연결</span><br><b>다음 학습까지</b><br>선수개념 · K-MOOC · 7일 처방</div>", unsafe_allow_html=True)
    st.stop()

tid = st.session_state.thread_id
history = vals.get("quiz_history") or []

st.markdown(
    f"""
    <div class="em-hero">
      <div class="em-eyebrow">학습 중인 자료</div>
      <h1>{vals.get('document_subject', '')}</h1>
      <p>{' · '.join(vals.get('main_topics', [])[:6])}</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_sum, tab_qa, tab_quiz, tab_report, tab_growth = st.tabs(
    ["📘 요약 노트", "💬 PDF 질문", "📝 10문제 풀기", "📋 학습 처방", "📈 성장 기록"]
)

# ---- 4-1. 요약 노트 (Node 1 결과) -------------------------------------------
with tab_sum:
    st.markdown(vals["summary_markdown"])

# ---- 4-2. PDF 질문 (Node 2 · 횟수 제한 없는 Q&A) ------------------------------
with tab_qa:
    st.caption("PDF 원문에서 찾은 내용만 답합니다. 문서에 없으면 ‘찾을 수 없음’으로 안내합니다.")
    chat_log = st.session_state.chat.setdefault(tid, [])
    for role, text in chat_log:
        with st.chat_message(role):
            st.markdown(text)

    question = st.chat_input("PDF 내용에 대해 질문하세요")
    if question:
        chat_log.append(("user", question))
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("PDF에서 근거를 찾는 중..."):
                res = run_agent({"mode": "qa", "user_question": question})
            st.markdown(res["final_output"])
        chat_log.append(("assistant", res["final_output"]))

# ---- 4-3. 10문제 풀기 (Node 3 출제 → Node 4 채점 → 5-A/5-B 분기) ------------
with tab_quiz:
    attempt_no = len(history) + 1
    left, right = st.columns([3, 1])
    left.markdown(f"**제 {attempt_no}회차 도전**" + (" · 직전 약점 집중 출제" if history and history[-1].get("weak_concepts") else ""))
    if right.button("🆕 새 10문제 출제", use_container_width=True):
        with st.spinner("PDF 원문에서 10문제를 출제하는 중..."):
            run_agent({"mode": "quiz"})
        st.session_state.quiz_round += 1
        st.session_state.last_grading.pop(tid, None)
        st.rerun()

    quiz_items = vals.get("quiz_items") or []
    graded_md = st.session_state.last_grading.get(tid)

    if not quiz_items:
        st.info("‘새 10문제 출제’를 눌러 이해도 점검을 시작하세요.")
    elif graded_md:
        st.markdown(graded_md)
        st.success("💡 오답 클리닉과 7일 복습 계획은 ‘📋 학습 처방’ 탭에서 받을 수 있습니다.")
    else:
        st.caption("모든 문항은 업로드한 PDF 본문에 명시된 내용에서만 출제되었습니다.")
        with st.form(f"quiz_form_{tid}_{st.session_state.quiz_round}"):
            picks = []
            for q in quiz_items:
                st.markdown(
                    f"<div class='em-q'>문제 {q['question_no']}. {q['question']}</div>"
                    f"<div class='em-tag'># {q.get('concept_tag', '')}</div>",
                    unsafe_allow_html=True,
                )
                choice = st.radio(
                    f"문제 {q['question_no']}",
                    options=list(range(len(q["choices"]))),
                    format_func=lambda i, q=q: q["choices"][i],
                    index=None,
                    key=f"q_{tid}_{st.session_state.quiz_round}_{q['question_no']}",
                    label_visibility="collapsed",
                )
                picks.append(choice)
                st.write("")
            submitted = st.form_submit_button("✅ 답안 제출하고 채점받기", use_container_width=True)

        if submitted:
            if any(p is None for p in picks):
                missing = [str(q["question_no"]) for q, p in zip(quiz_items, picks) if p is None]
                st.warning(f"아직 고르지 않은 문항이 있습니다: {', '.join(missing)}번")
            else:
                answers = " ".join(str(p + 1) for p in picks)  # 원본 CLI와 같은 '2 1 4 ...' 형식
                with st.status("🔍 채점 · (6문제 미만 시) 선수개념 검색 · K-MOOC 강좌 추천 중...", expanded=True) as status:
                    res = run_agent({"mode": "grade_and_recommend", "student_answers": answers})
                    status.update(label="✅ 진단 완료", state="complete")
                st.session_state.last_grading[tid] = res["final_output"]
                st.rerun()

# ---- 4-4. 학습 처방 (Node 6 리포트) -----------------------------------------
with tab_report:
    if not history:
        st.info("먼저 ‘📝 10문제 풀기’에서 채점을 완료하면 1:1 오답 클리닉과 7일 처방을 받을 수 있습니다.")
    else:
        if st.button("📋 1:1 오답 클리닉 & 7일 처방 리포트 만들기", use_container_width=True):
            with st.spinner("누적 성장 추이와 오답을 분석해 처방 리포트를 만드는 중..."):
                run_agent({"mode": "report"})
            st.rerun()
        if vals.get("learning_report_markdown"):
            st.markdown(vals["learning_report_markdown"])

# ---- 4-5. 성장 기록 (quiz_history 누적) --------------------------------------
with tab_growth:
    if not history:
        st.info("아직 응시 기록이 없습니다.")
    else:
        first, last = history[0]["total_score"], history[-1]["total_score"]
        m1, m2, m3 = st.columns(3)
        m1.metric("응시 횟수", f"{len(history)}회")
        m2.metric("1회차 점수", f"{first}점")
        m3.metric("최근 점수", f"{last}점", delta=f"{last - first:+d}점" if len(history) > 1 else None)

        st.line_chart(
            {"점수": [h["total_score"] for h in history]},
            x_label="회차",
            y_label="점수",
        )

        latest = history[-1]
        c1, c2, c3 = st.columns(3)
        c1.markdown("**🎯 이번 약점**")
        c1.write(", ".join(latest.get("weak_concepts") or []) or "없음")
        c2.markdown("**🎉 극복한 개념**")
        c2.write(", ".join(latest.get("mastered_concepts") or []) or "해당 없음")
        c3.markdown("**🔁 잔존 약점**")
        c3.write(", ".join(latest.get("persistent_weak") or []) or "없음")

        st.dataframe(
            [
                {
                    "회차": h["attempt_no"],
                    "점수": h["total_score"],
                    "정답": h["correct_count"],
                    "오답": h["wrong_count"],
                    "약점 개념": ", ".join(h.get("weak_concepts") or []),
                }
                for h in history
            ],
            hide_index=True,
            use_container_width=True,
        )
