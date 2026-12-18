# ==============================================================================
# edumind_core.py — Streamlit UI(app.py)에서 import하는 에이전트 코어
# 원본 Colab 코드의 1~7장(설정 · RAG · ChromaDB · PydanticAI · LangGraph)을 그대로 옮기고,
# 8장의 input() 실행부는 app.py의 화면으로 대체했습니다.
# ------------------------------------------------------------------------------
# [전체 통합 코드] 3단계 Human-in-the-Loop + 누적 성취도 추적 학습 AI 에이전트
# - 시작 시: 이전 학습 세션 복원(요약·이력 즉시 로드) / Drive 저장 PDF 선택 / 새 PDF 업로드
# - 1단계(자동): PDF -> Markdown -> FAISS RAG 구축 & 중학생 눈높이 핵심 개념 상세 요약
# - 2단계(선택): [1] PDF 자유 Q&A  |  [2] 10문제 출제(재응시 시 약점 집중·중복방지) -> 누적 채점 -> 조건부 선수개념 -> K-MOOC 추천
# - 3단계(선택): [3] 프롬프트 엔지니어링(누적 성장 추이·CoT·대조 클리닉·7일 처방) 기반 1:1 학습 처방 리포트
# ==============================================================================
# (Colab 전용 !pip 명령 제거 → requirements.txt 사용)

import json
import os
import re
import sqlite3
import unicodedata
import uuid
from pathlib import Path
from typing import Literal, TypedDict

import chromadb
import fitz
import nest_asyncio
import numpy as np
import pymupdf4llm
import torch
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from pydantic_ai import Agent
from sentence_transformers import SentenceTransformer
from tavily import TavilyClient

try:
    from google.colab import drive, files
except ImportError:
    drive = None
    files = None

try:
    nest_asyncio.apply()
except RuntimeError:
    # Streamlit은 스크립트를 별도 스레드에서 실행하므로 이벤트 루프가 없을 수 있음
    pass

# ------------------------------------------------------------------------------
# 1. Google Drive 마운트 및 경로·모델 상수 설정
# ------------------------------------------------------------------------------
if drive is not None and not os.path.exists("/content/drive/MyDrive"):
    drive.mount("/content/drive")

# 로컬/서버 실행 시 EDUMIND_DATA_DIR 환경변수로 데이터 폴더 지정 (기본: Colab Drive 경로 또는 ./data)
_DEFAULT_DIR = "/content/drive/MyDrive/산대특" if drive is not None else "./data"
BASE_DIR = Path(os.getenv("EDUMIND_DATA_DIR", _DEFAULT_DIR))
UPLOAD_DIR = BASE_DIR / "uploaded_pdfs"
CHROMA_KMOOC_DIR = BASE_DIR / "chroma_kmooc_db"
CHECKPOINT_DB_PATH = BASE_DIR / "edumind_checkpoint.sqlite"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

if (BASE_DIR / ".env").exists():
    load_dotenv(dotenv_path=BASE_DIR / ".env")
else:
    load_dotenv()

LLM_MODEL = "openai:gpt-5-nano"
BGE_MODEL_NAME = "BAAI/bge-m3"
COLLECTION_NAME = "kmooc_courses_bge_m3_v1"

PREREQ_PASS_THRESHOLD = 6  # 6문제 미만(< 6) 정답 시 선수학습 개념 자동 출력
MAX_RECOMMENDATIONS = 5
KMOOC_SIMILARITY_THRESHOLD = 0.45

RAG_VECTORSTORE_CACHE: dict[str, FAISS] = {}


# ------------------------------------------------------------------------------
# 2. BAAI/bge-m3 임베딩 래퍼 (ChromaDB 구축 시와 동일 모델) 및 유틸리티
# ------------------------------------------------------------------------------
class BgeM3Embeddings(Embeddings):
    def __init__(self, model_name: str = BGE_MODEL_NAME):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(model_name, device=device)
        self.model.max_seq_length = 512

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vecs = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return vecs.tolist()

    def embed_query(self, text: str) -> list[float]:
        vec = self.model.encode([text], normalize_embeddings=True, show_progress_bar=False)[0]
        return vec.tolist()


bge_embeddings = BgeM3Embeddings(BGE_MODEL_NAME)


def normalize_title_key(title: str) -> str:
    return re.sub(r"\s+", "", str(title or "")).lower()


def extract_choice_number(raw_val: str) -> str:
    m = re.search(r"[1-4]", str(raw_val or ""))
    return m.group(0) if m else "미입력"


def find_choice_text(choices: list[str], num_str: str) -> str:
    if num_str not in {"1", "2", "3", "4"}:
        return "미입력"
    for c in choices:
        c_clean = str(c).strip()
        if c_clean.startswith(f"{num_str})") or c_clean.startswith(f"{num_str}."):
            return c_clean
    idx = int(num_str) - 1
    if 0 <= idx < len(choices):
        return str(choices[idx]).strip()
    return f"{num_str}번"


# ------------------------------------------------------------------------------
# 3. PDF 업로드 · 기존 세션 복원 · Markdown 변환 + FAISS RAG 구축
# ------------------------------------------------------------------------------
def upload_pdf_from_colab() -> Path | None:
    if files is None:
        raise RuntimeError("Google Colab 환경에서만 실행할 수 있습니다.")

    print("📂 학습할 PDF 파일을 선택해 주세요...", flush=True)
    uploaded = files.upload()
    if not uploaded:
        print("⚠️ 업로드된 파일이 없습니다.", flush=True)
        return None

    for raw_name, file_bytes in uploaded.items():
        clean_name = unicodedata.normalize("NFC", raw_name)
        if not clean_name.lower().endswith(".pdf"):
            print(f"⚠️ PDF 파일이 아니므로 건너뜁니다: {clean_name}", flush=True)
            continue

        saved_path = UPLOAD_DIR / clean_name
        with open(saved_path, "wb") as f:
            f.write(file_bytes)
        print(f'✅ 업로드 완료: "{clean_name}"', flush=True)
        return saved_path

    return None


def list_saved_sessions(app, conn: sqlite3.Connection) -> list[dict]:
    """체크포인트 DB에서 요약이 완료된 기존 학습 세션 목록 조회"""
    sessions: list[dict] = []
    try:
        rows = conn.execute("SELECT DISTINCT thread_id FROM checkpoints").fetchall()
    except sqlite3.OperationalError:
        return []

    for (tid,) in rows:
        snap = app.get_state({"configurable": {"thread_id": tid}})
        vals = snap.values if snap else {}
        if vals.get("summary_markdown") and vals.get("pdf_path"):
            pdf_name = Path(str(vals["pdf_path"])).name
            history = vals.get("quiz_history") or []
            last_score = f"{history[-1]['total_score']}점" if history else "미응시"
            sessions.append({
                "thread_id": tid,
                "pdf_name": pdf_name,
                "subject": vals.get("document_subject", pdf_name),
                "attempt_count": len(history),
                "last_score": last_score,
            })
    return sessions


def select_or_upload_source(app, conn: sqlite3.Connection) -> tuple[str, Path | None, bool]:
    """
    이전 학습 세션 복원, Google Drive 저장 PDF 선택, 또는 새 PDF 업로드를 통합 처리.
    반환값: (session_id, pdf_path, is_resumed_session)
    """
    saved_sessions = list_saved_sessions(app, conn)
    saved_pdfs = sorted(UPLOAD_DIR.glob("*.pdf"), key=lambda p: p.stat().st_mtime, reverse=True)

    if not saved_sessions and not saved_pdfs:
        new_path = upload_pdf_from_colab()
        return f"session_{uuid.uuid4().hex[:8]}", new_path, False

    print("\n" + "=" * 80, flush=True)
    print("📚 [학습 자료 불러오기 — 재업로드 없이 기존 자료/세션을 선택할 수 있습니다]", flush=True)
    print("   [0] 📤 새 PDF 파일 업로드 (내 PC에서 선택)", flush=True)

    option_map: dict[str, tuple[str, Path, bool]] = {}
    idx = 1

    if saved_sessions:
        print("\n   ── ♻️ 이전 학습 세션 그대로 이어하기 (요약·응시 이력 즉시 복원) ──", flush=True)
        for s in saved_sessions:
            print(
                f"   [{idx}] {s['pdf_name']} | 주제: {s['subject']} "
                f"(응시 {s['attempt_count']}회 · 최근 {s['last_score']})",
                flush=True,
            )
            option_map[str(idx)] = (s["thread_id"], Path(s["pdf_name"]), True)
            option_map[str(idx)] = (s["thread_id"], UPLOAD_DIR / s["pdf_name"], True)
            idx += 1

    if saved_pdfs:
        print("\n   ── 📂 Google Drive 저장 PDF로 새 세션 시작 (재업로드 생략) ──", flush=True)
        for p in saved_pdfs:
            print(f"   [{idx}] {p.name}", flush=True)
            option_map[str(idx)] = (f"session_{uuid.uuid4().hex[:8]}", p, False)
            idx += 1

    print("=" * 80, flush=True)
    sel = input(f"👉 번호 선택 (0 ~ {idx - 1}, 엔터 시 0번 새 업로드): ").strip()

    if sel in option_map:
        tid, path_obj, is_resumed = option_map[sel]
        if not path_obj.exists():
            print(f"⚠️ 경로에 원본 PDF가 없어 새로 업로드해야 합니다: {path_obj}", flush=True)
            new_path = upload_pdf_from_colab()
            return f"session_{uuid.uuid4().hex[:8]}", new_path, False
        return tid, path_obj, is_resumed

    new_path = upload_pdf_from_colab()
    return f"session_{uuid.uuid4().hex[:8]}", new_path, False


def extract_clean_markdown_from_pdf(pdf_path: str) -> str:
    md_text: str = pymupdf4llm.to_markdown(pdf_path)
    md_text = re.sub(r"!\[.*?\]\(.*?\)", "", md_text)
    md_text = re.sub(r"\n{3,}", "\n\n", md_text).strip()

    if len(md_text) < 200:
        doc = fitz.open(pdf_path)
        pages_md = [
            f"## 페이지 {idx}\n\n{page.get_text('text').strip()}"
            for idx, page in enumerate(doc, 1)
            if page.get_text("text").strip()
        ]
        fallback = "\n\n".join(pages_md).strip()
        if len(fallback) > len(md_text):
            md_text = fallback

    return md_text


def convert_pdf_to_markdown_rag(pdf_path: str | Path) -> tuple[str, list[dict], FAISS]:
    path_str = str(pdf_path)
    md_text = extract_clean_markdown_from_pdf(path_str)
    print(f"📄 [PDF -> Markdown 변환 완료] 총 {len(md_text):,}자", flush=True)

    md_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "대제목"), ("##", "중제목"), ("###", "소제목")],
        strip_headers=False,
    )
    header_docs = md_splitter.split_text(md_text)

    recursive_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    chunk_docs = recursive_splitter.split_documents(header_docs)
    if not chunk_docs:
        chunk_docs = [Document(page_content=md_text, metadata={"source": path_str})]

    vectorstore = FAISS.from_documents(chunk_docs, bge_embeddings)
    RAG_VECTORSTORE_CACHE[path_str] = vectorstore

    serialized_chunks = [{"content": d.page_content, "metadata": d.metadata} for d in chunk_docs]
    print(f"🔎 [{BGE_MODEL_NAME} FAISS RAG 구축 완료] 총 {len(serialized_chunks)}개 청크", flush=True)
    return md_text, serialized_chunks, vectorstore


def get_rag_vectorstore(pdf_path: str, serialized_chunks: list[dict]) -> FAISS:
    if pdf_path in RAG_VECTORSTORE_CACHE:
        return RAG_VECTORSTORE_CACHE[pdf_path]
    docs = [Document(page_content=c["content"], metadata=c.get("metadata", {})) for c in serialized_chunks]
    vs = FAISS.from_documents(docs, bge_embeddings)
    RAG_VECTORSTORE_CACHE[pdf_path] = vs
    return vs


def sample_whole_document(serialized_chunks: list[dict], max_samples: int = 6) -> str:
    if len(serialized_chunks) <= max_samples:
        return "\n\n---\n\n".join(c["content"] for c in serialized_chunks)
    indices = np.linspace(0, len(serialized_chunks) - 1, num=max_samples, dtype=int)
    return "\n\n---\n\n".join(serialized_chunks[i]["content"] for i in indices)


def merge_chunks_for_summary(serialized_chunks: list[dict], max_sections: int = 6) -> list[dict]:
    if len(serialized_chunks) <= max_sections:
        return serialized_chunks
    group_size = int(np.ceil(len(serialized_chunks) / max_sections))
    return [
        {
            "content": "\n\n".join(c["content"] for c in serialized_chunks[i : i + group_size]),
            "metadata": serialized_chunks[i].get("metadata", {}),
        }
        for i in range(0, len(serialized_chunks), group_size)
    ]


def retrieve_rag_context(vectorstore: FAISS, queries: list[str], k_per_query: int = 4) -> str:
    seen: set[str] = set()
    blocks: list[str] = []
    for q in queries:
        if not q.strip():
            continue
        for doc in vectorstore.similarity_search(q, k=k_per_query):
            content = doc.page_content.strip()
            if content and content not in seen:
                seen.add(content)
                blocks.append(content)
    return "\n\n---\n\n".join(blocks)


# ------------------------------------------------------------------------------
# 4. ChromaDB 강좌 검색기 (BAAI/bge-m3 동일 벡터 공간 조회)
# ------------------------------------------------------------------------------
class KmoocBgeChromaRetriever:
    """BAAI/bge-m3로 사전 임베딩된 ChromaDB 컬렉션에서 중복 제목을 제외하고 최대 5개 강좌를 검색"""
    def __init__(self, chroma_dir: Path, preferred_collection: str = COLLECTION_NAME):
        sqlite_file = chroma_dir / "chroma.sqlite3"
        if not chroma_dir.exists() or not sqlite_file.exists():
            raise FileNotFoundError(
                f"ChromaDB 파일이 경로에 없습니다: {sqlite_file}\n"
                f"Google Drive 마운트 상태와 ChromaDB 생성 파일의 저장 경로를 확인해 주세요."
            )

        self.client = chromadb.PersistentClient(path=str(chroma_dir))
        all_cols = self.client.list_collections()
        col_names = [c.name for c in all_cols]

        if not col_names:
            raise RuntimeError(f"'{chroma_dir}' 경로에 저장된 컬렉션이 없습니다.")

        target_name = preferred_collection if preferred_collection in col_names else None
        if target_name is None:
            for c in all_cols:
                if c.count() > 0:
                    target_name = c.name
                    break
            if target_name is None:
                target_name = col_names[0]

        self.collection = self.client.get_collection(name=target_name)
        count = self.collection.count()

        dim = 1024
        if count > 0:
            sample = self.collection.peek(limit=1)
            if sample.get("embeddings") is not None and len(sample["embeddings"]) > 0:
                dim = len(sample["embeddings"][0])

        if dim != 1024:
            raise ValueError(
                f"ChromaDB 컬렉션('{target_name}')의 벡터 차원({dim})이 {BGE_MODEL_NAME}(1024차원)과 다릅니다."
            )

        print(f"✅ [ChromaDB 연결 완료] 컬렉션: '{target_name}' | 강좌 수: {count:,}건 | 모델: {BGE_MODEL_NAME} (1024차원)", flush=True)

    def search(
        self,
        weak_concepts: list[str],
        top_k: int = MAX_RECOMMENDATIONS,
        min_similarity: float = KMOOC_SIMILARITY_THRESHOLD,
    ) -> list[dict]:
        query_text = " ".join(weak_concepts).strip()
        if not query_text or self.collection.count() == 0:
            return []

        q_vec = bge_embeddings.embed_query(query_text)
        res = self.collection.query(
            query_embeddings=[q_vec],
            n_results=min(top_k * 4, self.collection.count()),
            include=["metadatas", "distances"],
        )

        matched: list[dict] = []
        seen_title_keys: set[str] = set()

        for meta, dist in zip(res["metadatas"][0], res["distances"][0]):
            sim = round(float(1.0 - dist), 4)
            if sim < min_similarity:
                continue

            name = meta.get("name", "").strip()
            t_key = normalize_title_key(name)
            if not t_key or t_key in seen_title_keys:
                continue
            seen_title_keys.add(t_key)

            item = dict(meta)
            item["semantic_score"] = sim
            matched.append(item)

            if len(matched) >= top_k:
                break

        return matched


kmooc_retriever = KmoocBgeChromaRetriever(CHROMA_KMOOC_DIR, COLLECTION_NAME)


# ------------------------------------------------------------------------------
# 5. PydanticAI 스키마 및 에이전트 정의
# ------------------------------------------------------------------------------
class DocumentTopicSpec(BaseModel):
    document_subject: str = Field(description="PDF 학습 자료의 전체 주제명")
    main_topics: list[str] = Field(description="PDF 본문에 실제로 등장하는 핵심 개념 키워드 3~5개")


class ConceptDetailItem(BaseModel):
    concept_name: str = Field(description="PDF 원문에 등장하는 핵심 개념 또는 용어 이름")
    detailed_factual_summary: str = Field(
        description="PDF 본문에 적힌 내용만을 바탕으로 중학생이 이해하기 쉽게 핵심 개념을 상세히 풀어쓴 요약 (문서에 없는 외부 지식·추측 절대 금지)"
    )


class SectionConceptSummary(BaseModel):
    section_title: str = Field(description="이 구간의 PDF 원문 소주제")
    concepts: list[ConceptDetailItem] = Field(
        description="이 구간에 등장하는 핵심 개념별 중학생 눈높이 상세 요약 리스트"
    )


class PdfQaResponse(BaseModel):
    is_found_in_pdf: bool = Field(
        description="질문에 답할 수 있는 근거가 제공된 [PDF 검색 청크] 안에 실제로 존재하면 True, 없으면 False"
    )
    answer: str = Field(
        description="PDF 본문 내용만을 근거로 중학생 눈높이에서 알기 쉽게 설명한 답변 (근거가 없으면 '첨부된 PDF 본문에서는 해당 내용을 찾을 수 없습니다.'로 답변)"
    )
    source_quotes: list[str] = Field(
        description="답변의 직접적인 근거가 된 PDF 원문 문장 인용 리스트 (없으면 빈 리스트)"
    )
    related_keywords: list[str] = Field(
        description="질문과 연결된 PDF 내 핵심 개념 키워드 1~3개"
    )


class GroundedQuizItem(BaseModel):
    question_no: int = Field(description="문항 번호 (1부터 10까지)")
    concept_tag: str = Field(description="평가 대상 세부 개념 키워드")
    question: str = Field(description="기초~중하 난이도의 명확한 문제 본문")
    choices: list[str] = Field(description="4지선다 보기 리스트 (['1) ...', '2) ...', '3) ...', '4) ...'])")
    correct_number: str = Field(description="정답 번호 ('1', '2', '3', '4' 중 하나)")
    explanation: str = Field(description="PDF 본문 내용에 근거한 해설")
    source_quote: str = Field(description="문제 출제의 직접적 근거가 된 PDF 마크다운 원문 문장 그대로 인용")


class GroundedQuizSet(BaseModel):
    quizzes: list[GroundedQuizItem] = Field(description="PDF 명시 사실만 기반한 10문항")


class ParsedStudentAnswer(BaseModel):
    question_no: int = Field(description="문항 번호 (1~10)")
    user_choice: str = Field(description="학생이 입력한 답안 번호 ('1', '2', '3', '4' 중 하나, 미입력 시 '미입력')")
    brief_wrong_reason: str = Field(
        description="학생 답안이 정답과 다를 경우 왜 틀렸는지 1줄로 간략히 설명 (정답이면 '정답입니다.')"
    )


class BatchGradingResult(BaseModel):
    parsed_answers: list[ParsedStudentAnswer] = Field(description="1번부터 10번까지 학생 제출 답안 파싱 및 오답 사유")
    weak_concepts: list[str] = Field(description="틀린 문항들의 concept_tag를 종합한 핵심 약점 개념 리스트")
    overall_diagnosis: str = Field(description="학생의 이해도에 대한 간략한 종합 진단")


class PrerequisiteTargetItem(BaseModel):
    weak_concept: str = Field(description="학생이 틀린 약점 개념 키워드")
    prerequisite_concept: str = Field(description="이 약점 개념을 이해하기 위해 먼저 알아야 할 핵심 선수학습(기초) 개념명")
    search_query: str = Field(description="Tavily 웹 검색에 사용할 정확하고 간결한 한국어 개념 검색어")
    why_prerequisite: str = Field(description="왜 이 선수 개념을 먼저 알아야 약점 개념이 이해되는지 한 줄 설명")


class PrerequisitePlan(BaseModel):
    targets: list[PrerequisiteTargetItem] = Field(
        description="약점 개념별로 도출한 핵심 선수학습 개념 목록 (최대 5개)"
    )


class FactualPrerequisiteGuideItem(BaseModel):
    weak_concept: str = Field(description="연결된 약점 개념")
    prerequisite_concept: str = Field(description="선수학습 개념명")
    why_prerequisite: str = Field(description="이 개념이 선행되어야 하는 이유")
    factual_explanation: str = Field(
        description="전달된 [Tavily 웹 검색 결과 본문]에 명시된 사실만을 바탕으로 알기 쉽게 정리한 선수학습 개념 설명 (검색 결과에 없는 내용 추측·창작 금지)"
    )
    quoted_evidence: str = Field(description="설명의 근거가 된 검색 결과 핵심 문장 요약")
    source_title: str = Field(description="근거 출처 웹페이지 제목")
    source_url: str = Field(description="전달된 검색 결과에 포함된 실제 출처 URL 그대로 기재")


class FactualPrerequisiteReport(BaseModel):
    overall_learning_path: str = Field(description="선수학습 개념부터 약점 개념까지 이어지는 전체 학습 순서 가이드")
    guides: list[FactualPrerequisiteGuideItem] = Field(description="검증된 선수학습 개념별 팩트 가이드 리스트")


class RecommendationItemReason(BaseModel):
    title_or_name: str = Field(description="추천된 강좌명")
    matched_weak_concept: str = Field(description="보완해주는 개념 및 오답 문항")
    data_basis: str = Field(description="ChromaDB 유사도 점수 및 강좌 상세정보 근거")
    recommendation_reason: str = Field(description="제공된 팩트 데이터에 근거한 추천 이유")


class CourseRecommendationReport(BaseModel):
    overall_basis_summary: str = Field(description="ChromaDB 임베딩 기반 K-MOOC 강좌 추천 근거 요약")
    reasons: list[RecommendationItemReason] = Field(description="전달된 강좌 리스트에 대한 추천 근거")


class MisconceptionClinicItem(BaseModel):
    question_no: int = Field(description="틀린 문항 번호")
    concept_tag: str = Field(description="해당 문항의 핵심 개념")
    contrastive_trap_analysis: str = Field(
        description="[대조 분석] 학생이 고른 오답 보기와 실제 정답 보기를 대조하고, 해당 문항의 source_quote 원문 근거를 인용해 왜 그 보기에 끌렸는지 분석"
    )
    feynman_analogy: str = Field(
        description="[파인만 기법] 중학생도 한 번에 이해할 수 있는 일상생활 비유 1~2문장"
    )


class DailyStudyPrescription(BaseModel):
    day_label: str = Field(description="학습 일차 (예: 'Day 1', 'Day 2', ..., 'Day 7')")
    focus_theme: str = Field(description="그날의 핵심 학습 목표")
    concrete_action: str = Field(
        description="제공된 [PDF 요약 노트], [선수학습 개념], [추천된 K-MOOC 강좌명]만을 인용한 구체적 실행 미션"
    )
    duration: str = Field(description="권장 학습 시간 (예: '30분')")


class PersonalizedLearningReport(BaseModel):
    cot_diagnostic_reasoning: str = Field(
        description="[Chain-of-Thought 4단계 추론] 1)점수·정답률 및 회차별 성장 추이 평가 -> 2)오답 문항의 공통 인지적 약점 도출 -> 3)선수학습 개념과 K-MOOC 강좌 연계 전략 -> 4)극복 개념을 제외한 잔존 약점 중심 7일 복습 배분 논리"
    )
    mastery_grade: str = Field(
        description="성취도 등급 (예: 'S등급 (완벽 숙달)', 'A등급 (우수·일부 보완)', 'B등급 (기초 다지기 필요)', 'C등급 (선수학습 집중 처방)')"
    )
    growth_trend_summary: str = Field(
        description="누적 응시 이력(quiz_history)을 바탕으로 1회차부터 현재 회차까지의 점수 상승/변화 추이, 극복한 개념(mastered_concepts), 끝까지 남은 잔존 약점 개념(persistent_weak)을 요약한 성장 리포트 (첫 응시인 경우 현재 기준점과 목표 제시)"
    )
    executive_summary: str = Field(description="학생의 현재 이해 수준과 누적 성장 결과, 핵심 처방 방향을 3문장으로 압축한 총평")
    misconception_clinics: list[MisconceptionClinicItem] = Field(
        description="틀린 문항별 대조 오개념 교정 클리닉 (전 문항 정답 시 빈 리스트)"
    )
    seven_day_plan: list[DailyStudyPrescription] = Field(
        description="Day 1부터 Day 7까지 7일간의 단계별 맞춤 학습 처방 스케줄"
    )
    coach_closing_note: str = Field(description="학습 동기를 높이는 1:1 전담 코치의 격려 및 실천 조언")


topic_extractor_agent = Agent(
    LLM_MODEL,
    output_type=DocumentTopicSpec,
    system_prompt="제공된 PDF 본문 샘플에서 전체 주제명과 실제 본문에 등장하는 핵심 개념 키워드 3~5개를 추출하세요.",
)

concept_summary_agent = Agent(
    LLM_MODEL,
    output_type=SectionConceptSummary,
    system_prompt=(
        "당신은 중학생 눈높이에 맞춰 학습 자료의 핵심 개념을 상세하게 요약해주는 선생님입니다.\n"
        "1. 오직 제공된 [PDF 원문 텍스트]에 명시된 사실, 정의, 원리, 예시만을 사용해 핵심 개념을 상세히 요약하세요.\n"
        "2. PDF에 없는 외부 배경지식, 추론, 창작은 절대 추가하지 마세요 (할루시네이션 엄격 금지).\n"
        "3. 어려운 용어는 PDF 문맥 안에서 중학생이 이해하기 쉬운 문장으로 풀어서 정리하세요."
    ),
)

pdf_qa_agent = Agent(
    LLM_MODEL,
    output_type=PdfQaResponse,
    system_prompt=(
        "당신은 업로드된 PDF 학습 자료만을 근거로 학생의 질문에 답하는 1:1 튜터입니다.\n"
        "1. 오직 전달된 [PDF RAG 검색 결과]에 명시된 사실만을 사용해 중학생이 이해하기 쉽게 답변하세요.\n"
        "2. PDF에 없는 외부 지식, 추측, 일반 상식을 섞어 답변하지 마세요 (할루시네이션 엄격 금지).\n"
        "3. 검색된 내용만으로 답을 알 수 없다면 반드시 is_found_in_pdf=False로 설정하고, 문서에 해당 내용이 없다고 솔직히 안내하세요.\n"
        "4. 답변에 사용한 핵심 원문 문장을 source_quotes에 그대로 인용하세요."
    ),
)

quiz_generator_agent = Agent(
    LLM_MODEL,
    output_type=GroundedQuizSet,
    system_prompt=(
        "당신은 철저한 원문 기반 평가 출제자입니다.\n"
        "1. 오직 [RAG 검색 마크다운 학습 자료]에 명시된 사실만을 근거로 중학생 수준의 쉬운 4지선다 10문제를 출제하세요.\n"
        "2. PDF에 없는 내용은 절대 출제하지 마세요.\n"
        "3. 모든 문항마다 근거 원문을 'source_quote'에 그대로 인용하세요.\n"
        "4. [이전 응시 이력]이 함께 전달된 경우, 기존에 출제된 문항과 동일한 문제는 피해서 새로운 변형 문제를 출제하고 이전 약점 개념의 이해 여부를 집중 검증하세요."
    ),
)

batch_grader_agent = Agent(
    LLM_MODEL,
    output_type=BatchGradingResult,
    system_prompt=(
        "학생이 입력한 1~10번 답안 문자열을 정확히 파싱하고, 출제된 정답과 비교하여 "
        "틀린 문항의 간략한 오답 이유(brief_wrong_reason)와 보완해야 할 핵심 약점 개념(weak_concepts)을 도출하세요."
    ),
)

prerequisite_planner_agent = Agent(
    LLM_MODEL,
    output_type=PrerequisitePlan,
    system_prompt=(
        "당신은 교육과정 설계 전문가입니다. 학생의 약점 개념(weak_concepts)과 전체 학습 주제를 보고, "
        "각 약점 개념을 이해하기 위해 선행되어야 하는 기초·선수학습 개념을 최대 5개 도출하고 "
        "백과사전/교육 자료 검색에 적합한 검색어(search_query)를 만드세요."
    ),
)

prerequisite_fact_agent = Agent(
    LLM_MODEL,
    output_type=FactualPrerequisiteReport,
    system_prompt=(
        "당신은 팩트 기반 선수학습 개념 튜터입니다.\n"
        "[절대 준수 규칙]\n"
        "1. 오직 전달된 [Tavily 웹 검색 결과]의 본문 내용만을 근거로 선수학습 개념을 알기 쉽게 정리하세요.\n"
        "2. 검색 결과에 없는 수치, 정의, 외부 지식을 절대 지어내지 마세요 (할루시네이션 엄격 금지).\n"
        "3. source_url에는 반드시 전달된 검색 결과의 실제 URL만 그대로 사용하세요."
    ),
)

course_reason_agent = Agent(
    LLM_MODEL,
    output_type=CourseRecommendationReport,
    system_prompt=(
        "전달된 K-MOOC 강좌 리스트(최대 5개)의 강좌 상세정보와 ChromaDB 유사도 데이터만을 바탕으로 추천 근거를 작성하세요. "
        "전달되지 않은 강좌나 내용은 절대 지어내지 마세요."
    ),
)

learning_report_agent = Agent(
    LLM_MODEL,
    output_type=PersonalizedLearningReport,
    system_prompt=(
        "당신은 데이터 기반으로 학생의 오개념을 교정하고 실행 가능한 학습 로드맵을 설계하는 '1:1 전담 학습 컨설턴트'입니다.\n"
        "다음 5가지 프롬프트 엔지니어링 원칙을 반드시 준수하여 리포트를 작성하세요.\n\n"
        "[원칙 1: 누적 성장 추이 반영 (Longitudinal Progress Tracking)]\n"
        "- 전달된 [누적 응시 이력(quiz_history)]을 분석하여 1회차 대비 현재 회차의 점수 상승폭, 극복한 개념(mastered_concepts), 반복해서 틀린 잔존 약점(persistent_weak)을 'growth_trend_summary'와 'seven_day_plan'에 명확히 반영하세요.\n\n"
        "[원칙 2: Chain-of-Thought(단계적 추론) 선행]\n"
        "- 리포트 본문을 채우기 전 'cot_diagnostic_reasoning' 필드에 반드시 4단계(1.점수 및 누적 성장 추이 평가 -> 2.오답 간 공통 오개념 패턴 -> 3.선수학습·K-MOOC 강좌 연결 전략 -> 4.극복 개념을 제외한 잔존 약점 중심 7일 복습 배분 논리)를 논리적으로 서술하세요.\n\n"
        "[원칙 3: 대조 프롬프팅(Contrastive Misconception Clinic) & 파인만 비유]\n"
        "- 모든 오답 문항에 대해 '학생이 선택한 보기'와 '실제 정답 보기'를 직접 대조하고, 해당 문항의 'source_quote'에 포함된 PDF 원문 근거를 인용해 왜 착각했는지 함정을 분석한 뒤 일상 비유 1~2문장을 제시하세요.\n\n"
        "[원칙 4: Few-Shot 출력 품질 기준 (모범 작성 예시)]\n"
        "- 모범 오개념 클리닉 예시:\n"
        "  * 대조 분석: '학생은 표본평균의 분산을 모분산과 같다고 보아 2번을 선택했으나, 실제 정답 3번은 표본 크기 n으로 나눈 σ²/n입니다. PDF 원문(\"표본평균의 분산은 모분산을 표본의 크기 n으로 나눈 값이다\")에서 보듯 표본이 커질수록 평균의 흩어짐이 줄어든다는 핵심 차이를 놓쳤습니다.'\n"
        "  * 파인만 비유: '한 명씩 키를 잴 때보다 30명 반 평균 키를 잴 때 들쭉날쭉함이 훨씬 줄어드는 것과 같습니다.'\n"
        "- 모범 7일 처방 예시:\n"
        "  * Day 1 | 선수개념 기초 다지기 | PDF 요약 노트의 '확률변수' 정의 복습 후 선수개념 가이드의 '집합과 경우의 수' 핵심 정리 3회 정독 | 30분\n\n"
        "[원칙 5: 엄격한 팩트 그라운딩]\n"
        "- 'seven_day_plan'에서 강좌나 자료를 언급할 때는 반드시 전달된 [추천된 K-MOOC 강좌 목록]과 [선수학습 개념 목록]에 실제로 존재하는 이름만 사용하세요. 존재하지 않는 책·강좌·사이트를 절대 만들어내지 마세요."
    ),
)


# ------------------------------------------------------------------------------
# 6. LangGraph 상태(State) 및 노드(Nodes) 정의
# ------------------------------------------------------------------------------
class StudyAgentState(TypedDict):
    mode: Literal["summarize", "qa", "quiz", "grade_and_recommend", "report"]
    pdf_path: str
    user_question: str
    student_answers: str
    document_subject: str
    main_topics: list[str]
    markdown_chunks: list[dict]
    rag_retrieved_context: str
    summary_markdown: str
    qa_answer_markdown: str
    quiz_items: list[dict]
    quiz_markdown: str
    quiz_history: list[dict]
    grading_summary: dict
    grading_markdown: str
    prerequisite_guides: list[dict]
    recommended_courses: list[dict]
    learning_report_markdown: str
    final_output: str


def prepare_and_summarize_node(state: StudyAgentState) -> dict:
    """[Node 1 - 자동 출력] PDF -> Markdown -> FAISS RAG 구축 및 중학생 수준 핵심 개념 상세 요약"""
    _, serialized_chunks, vectorstore = convert_pdf_to_markdown_rag(state["pdf_path"])
    whole_sample = sample_whole_document(serialized_chunks, max_samples=6)

    topic_spec: DocumentTopicSpec = topic_extractor_agent.run_sync(
        f"[PDF 전체 구간 샘플]\n{whole_sample[:6000]}"
    ).output

    rag_context = retrieve_rag_context(
        vectorstore=vectorstore,
        queries=topic_spec.main_topics + [topic_spec.document_subject],
        k_per_query=4,
    )

    sections = merge_chunks_for_summary(serialized_chunks, max_sections=6)
    parts = [
        f"## 📘 중학생 수준 핵심 개념 상세 요약 노트\n"
        f"- **학습 주제:** {topic_spec.document_subject}\n"
        f"- **핵심 키워드:** {', '.join(topic_spec.main_topics)}\n"
        f"- **요약 기준:** 첨부된 PDF 본문 내용만 기반 (외부 추론 없음)\n"
    ]

    for idx, sec in enumerate(sections, 1):
        sec_text = sec["content"].strip()
        if not sec_text:
            continue

        sec_sum: SectionConceptSummary = concept_summary_agent.run_sync(
            f"[PDF 원문 텍스트 (구간 {idx}/{len(sections)})]\n{sec_text}\n\n"
            f"위 원문에 적힌 핵심 개념만 뽑아 중학생이 이해하기 쉽게 상세히 요약하세요. 원문에 없는 내용은 절대 쓰지 마세요."
        ).output

        parts.append(f"### 🔹 {idx}. {sec_sum.section_title}")
        for c in sec_sum.concepts:
            parts.append(f"- **{c.concept_name}**: {c.detailed_factual_summary}")
        parts.append("")
        print(f"   ↳ [구간 {idx}/{len(sections)} 핵심 개념 상세 요약 완료] {sec_sum.section_title}", flush=True)

    summary_md = "\n".join(parts)
    return {
        "document_subject": topic_spec.document_subject,
        "main_topics": topic_spec.main_topics,
        "markdown_chunks": serialized_chunks,
        "rag_retrieved_context": rag_context,
        "summary_markdown": summary_md,
        "quiz_history": [],
        "final_output": summary_md,
    }


def pdf_qa_node(state: StudyAgentState) -> dict:
    """[Node 2 - 사용자 선택 실행] 업로드된 PDF FAISS RAG 기반 자유 질문 답변 노드"""
    question = state.get("user_question", "").strip()
    if not question:
        msg = "⚠️ 질문이 입력되지 않았습니다."
        return {"qa_answer_markdown": msg, "final_output": msg}

    if not state.get("markdown_chunks"):
        msg = "⚠️ 먼저 PDF 파일을 업로드해 주세요."
        return {"qa_answer_markdown": msg, "final_output": msg}

    vectorstore = get_rag_vectorstore(state["pdf_path"], state["markdown_chunks"])
    docs = vectorstore.similarity_search(question, k=4)
    retrieved_context = "\n\n---\n\n".join(d.page_content.strip() for d in docs if d.page_content.strip())

    qa_res: PdfQaResponse = pdf_qa_agent.run_sync(
        f"[학습 자료 주제]\n{state.get('document_subject', '')}\n\n"
        f"[PDF RAG 검색 결과]\n{retrieved_context}\n\n"
        f"[학생 질문]\n{question}"
    ).output

    lines = [
        "### 💬 PDF 원문 기반 Q&A 답변\n",
        f"**Q. {question}**\n",
        f"{qa_res.answer}\n",
    ]

    if qa_res.is_found_in_pdf and qa_res.source_quotes:
        lines.append("**📌 PDF 원문 근거 인용:**")
        for quote in qa_res.source_quotes:
            lines.append(f'> *"{quote}"*')
        lines.append("")

    if qa_res.related_keywords:
        lines.append(f"**🏷️ 연관 핵심 개념:** `{', '.join(qa_res.related_keywords)}`")

    qa_md = "\n".join(lines)
    return {
        "qa_answer_markdown": qa_md,
        "final_output": qa_md,
    }


def generate_grounded_quiz_node(state: StudyAgentState) -> dict:
    """[Node 3 - 사용자 선택 실행] PDF RAG 사실 기반 10문제 출제 (재시험 시 이전 약점 집중·중복 방지)"""
    vectorstore = get_rag_vectorstore(state["pdf_path"], state["markdown_chunks"])
    history = state.get("quiz_history") or []
    attempt_no = len(history) + 1

    prev_weak_concepts = history[-1].get("weak_concepts", []) if history else []
    prev_asked_questions = [
        q_text
        for h in history
        for q_text in h.get("asked_questions", [])
    ]

    search_queries = [f"{t} 정의 원리 특징" for t in state["main_topics"]]
    if prev_weak_concepts:
        search_queries.extend([f"{w} 개념 원리 예시" for w in prev_weak_concepts])

    rag_quiz_source = retrieve_rag_context(
        vectorstore,
        queries=search_queries,
        k_per_query=4,
    ) or state["rag_retrieved_context"]

    history_instruction = ""
    if attempt_no > 1:
        history_instruction = (
            f"\n\n[이전 응시 이력 — 제 {attempt_no}회차 재도전 출제 지침]\n"
            f"- 직전 회차 약점 개념: {', '.join(prev_weak_concepts) if prev_weak_concepts else '없음 (심화 변형 출제)'}\n"
            f"- 위 약점 개념을 학생이 제대로 극복했는지 검증할 수 있도록 관련 문항 비중을 높여 출제하세요.\n"
            f"- 아래 [기존 출제 문항 목록]과 동일한 문제는 피하고 새로운 변형 문제로 10문항을 구성하세요:\n"
            f"{json.dumps(prev_asked_questions[-20:], ensure_ascii=False)}"
        )

    quiz_set: GroundedQuizSet = quiz_generator_agent.run_sync(
        f"다음 [RAG 검색 마크다운 학습 자료]에 명시된 사실만을 근거로 중학생 수준의 4지선다 10문제를 출제하세요.\n\n"
        f"[RAG 검색 마크다운 학습 자료]\n{rag_quiz_source}"
        f"{history_instruction}"
    ).output

    quiz_dicts = [q.model_dump() for q in quiz_set.quizzes]
    attempt_badge = f"제 {attempt_no}회차 도전" + (" · 이전 약점 집중 검증" if prev_weak_concepts else "")
    lines = [
        f"## 📝 핵심 개념 이해도 점검 문제 ({attempt_badge} · 총 10문항)\n",
        "> *모든 문항은 업로드한 PDF 본문에 명시된 내용에서만 출제되었습니다.*\n",
    ]
    for q in quiz_dicts:
        choices_str = "\n".join([f"   {c}" for c in q["choices"]])
        lines.append(f"**문제 {q['question_no']}.** {q['question']}\n{choices_str}\n")

    quiz_md = "\n".join(lines)
    print(f"▶ [10문제 출제 완료] 제 {attempt_no}회차 총 {len(quiz_dicts)}문항 생성", flush=True)
    return {
        "quiz_items": quiz_dicts,
        "quiz_markdown": quiz_md,
        "final_output": quiz_md,
    }


def grade_quiz_node(state: StudyAgentState) -> dict:
    """[Node 4 - 답안 제출 시 자동] 10문제 일괄 채점 -> 정답표 + 오답 정리 + 회차별 성장 추이 누적"""
    quiz_items = state.get("quiz_items", [])
    if not quiz_items:
        msg = "출제된 문제가 없습니다. 먼저 [2]번 메뉴에서 10문제를 생성해 주세요."
        return {
            "grading_summary": {"correct_count": 0, "weak_concepts": state.get("main_topics", [])},
            "grading_markdown": msg,
            "final_output": msg,
        }

    answer_key = json.dumps(
        [
            {
                "question_no": q["question_no"],
                "concept_tag": q["concept_tag"],
                "question": q["question"],
                "choices": q["choices"],
                "correct_number": q["correct_number"],
                "explanation": q["explanation"],
            }
            for q in quiz_items
        ],
        ensure_ascii=False,
    )
    llm_grading: BatchGradingResult = batch_grader_agent.run_sync(
        f"[출제 문항 및 정답]\n{answer_key}\n\n[학생 제출 답안]\n{state['student_answers']}"
    ).output

    parsed_map = {item.question_no: item for item in llm_grading.parsed_answers}

    verified_details: list[dict] = []
    wrong_items: list[dict] = []
    derived_weak_concepts: list[str] = []
    correct_count = 0

    for q in quiz_items:
        q_no = q["question_no"]
        correct_num = extract_choice_number(q["correct_number"])
        parsed_item = parsed_map.get(q_no)
        user_num = extract_choice_number(parsed_item.user_choice) if parsed_item else "미입력"
        is_correct = (user_num == correct_num)

        if is_correct:
            correct_count += 1
        else:
            if q["concept_tag"] not in derived_weak_concepts:
                derived_weak_concepts.append(q["concept_tag"])

        user_choice_text = find_choice_text(q["choices"], user_num)
        correct_choice_text = find_choice_text(q["choices"], correct_num)
        short_reason = (
            parsed_item.brief_wrong_reason
            if (parsed_item and parsed_item.brief_wrong_reason.strip() and parsed_item.brief_wrong_reason != "정답입니다.")
            else q["explanation"]
        )

        detail_record = {
            "question_no": q_no,
            "concept_tag": q["concept_tag"],
            "question": q["question"],
            "user_choice": user_num,
            "user_choice_text": user_choice_text,
            "correct_number": correct_num,
            "correct_choice_text": correct_choice_text,
            "is_correct": is_correct,
            "short_reason": short_reason,
            "source_quote": q.get("source_quote", ""),
        }
        verified_details.append(detail_record)
        if not is_correct:
            wrong_items.append(detail_record)

    total_score = int(round((correct_count / len(quiz_items)) * 100))
    weak_concepts = derived_weak_concepts or llm_grading.weak_concepts or state.get("main_topics", [])

    prev_history = list(state.get("quiz_history") or [])
    attempt_no = len(prev_history) + 1
    prev_score = prev_history[-1]["total_score"] if prev_history else None
    score_diff = (total_score - prev_score) if prev_score is not None else 0

    prev_weak = set(prev_history[-1]["weak_concepts"]) if prev_history else set()
    curr_weak = set(weak_concepts) if wrong_items else set()
    mastered_concepts = sorted(list(prev_weak - curr_weak)) if prev_history else []
    persistent_weak = sorted(list(prev_weak & curr_weak)) if prev_history else []

    current_history_entry = {
        "attempt_no": attempt_no,
        "total_score": total_score,
        "correct_count": correct_count,
        "wrong_count": len(wrong_items),
        "weak_concepts": weak_concepts if wrong_items else [],
        "mastered_concepts": mastered_concepts,
        "persistent_weak": persistent_weak,
        "asked_questions": [q["question"] for q in quiz_items],
    }
    updated_history = prev_history + [current_history_entry]

    header_cols = " | ".join([f"{d['question_no']}번" for d in verified_details])
    sep_cols = " | ".join([":---:"] * len(verified_details))
    ans_cols = " | ".join([f"**{d['correct_number']}번**" for d in verified_details])
    user_cols = " | ".join(
        [f"{d['user_choice']}번({'⭕' if d['is_correct'] else '❌'})" for d in verified_details]
    )

    lines = [
        f"## 📊 제 {attempt_no}회차 채점 결과 ({total_score}점 / 100점 · 정답 {correct_count}개 / 오답 {len(wrong_items)}개)\n",
        f"**종합 진단:** {llm_grading.overall_diagnosis}\n",
    ]

    if prev_history:
        diff_str = f"+{score_diff}점 상승 📈" if score_diff > 0 else (f"{score_diff}점 변동 📉" if score_diff < 0 else "동점 유지 ➖")
        mastered_str = ", ".join(mastered_concepts) if mastered_concepts else "해당 없음"
        persistent_str = ", ".join(persistent_weak) if persistent_weak else "없음 (모두 보완!)"
        lines.extend([
            "### 📈 누적 성취도 변화 (재학습 효과 분석)\n",
            f"- **점수 변화:** 1회차 `{prev_history[0]['total_score']}점` → 직전 `{prev_score}점` → **현재 `{total_score}점` ({diff_str})**",
            f"- **🎉 이번에 극복한 개념:** `{mastered_str}`",
            f"- **🔁 반복 보완이 필요한 잔존 약점:** `{persistent_str}`\n",
        ])

    lines.extend([
        "### ✅ 전체 정답표 (1번 ~ 10번)\n",
        f"| 문항 | {header_cols} |",
        f"| :--- | {sep_cols} |",
        f"| **정답** | {ans_cols} |",
        f"| **내 답** | {user_cols} |\n",
        f"### ❌ 틀린 문제 간략 정리 (총 {len(wrong_items)}문항)\n",
    ])

    if wrong_items:
        for w in wrong_items:
            lines.append(
                f"- **문제 {w['question_no']}번** (`{w['concept_tag']}`) : {w['question']}\n"
                f"  - 내 답: `{w['user_choice_text']}` ❌ → **정답: `{w['correct_choice_text']}`** ⭕\n"
                f"  - 간략 해설: {w['short_reason']}"
            )
    else:
        lines.append("- **틀린 문제가 없습니다! 모든 문항을 정확히 맞혔습니다.** 🎉")

    lines.append(f"\n**🎯 집중 학습 핵심 개념:** `{', '.join(weak_concepts)}`")

    grading_md = "\n".join(lines)
    grading_summary_dict = {
        "attempt_no": attempt_no,
        "total_score": total_score,
        "score_diff": score_diff,
        "correct_count": correct_count,
        "wrong_count": len(wrong_items),
        "details": verified_details,
        "weak_concepts": weak_concepts,
        "mastered_concepts": mastered_concepts,
        "persistent_weak": persistent_weak,
        "overall_diagnosis": llm_grading.overall_diagnosis,
    }

    print(
        f"▶ [제 {attempt_no}회차 채점 완료] {total_score}점 (정답 {correct_count} / 오답 {len(wrong_items)}) | "
        f"틀린 문항: {[w['question_no'] for w in wrong_items]}",
        flush=True,
    )
    return {
        "quiz_history": updated_history,
        "grading_summary": grading_summary_dict,
        "grading_markdown": grading_md,
        "prerequisite_guides": [],
        "recommended_courses": [],
        "learning_report_markdown": "",
        "final_output": grading_md,
    }


def prerequisite_concepts_node(state: StudyAgentState) -> dict:
    """
    [Node 5-A - 6문제 미만 정답 시 조건부 자동 출력]
    출력 근거(정답 개수)와 함께 약점 개념 보완에 필요한 선수학습 개념을 Tavily 팩트 기반으로 제공
    """
    grading = state.get("grading_summary", {})
    correct_count: int = grading.get("correct_count", 0)
    total_count: int = len(state.get("quiz_items", [])) or 10
    weak_concepts: list[str] = grading.get("weak_concepts") or state.get("main_topics", [])
    doc_subject: str = state.get("document_subject", "")

    trigger_basis = (
        f"총 {total_count}문제 중 **{correct_count}문제**를 맞혔으므로(기준: {PREREQ_PASS_THRESHOLD}문제 미만), "
        f"선수학습이 필요한 개념을 알려드립니다."
    )
    print(f"🧭 [선수학습 개념 노드 자동 실행] {correct_count}문제 맞췄으므로 선수학습이 필요한 개념을 분석합니다...", flush=True)

    tavily_key = os.getenv("TAVILY_API_KEY")
    section_lines = [
        "\n---\n",
        "## 🧩 선수학습(기초) 개념 보완 가이드 (Tavily 외부 웹 검색 팩트 기반)\n",
        f"> **📌 출력 근거:** {trigger_basis}\n",
    ]

    if not tavily_key:
        section_lines.append("- **⚠️ `TAVILY_API_KEY`가 설정되지 않아 외부 선수학습 개념 검색을 실행할 수 없습니다.**")
        return {
            "prerequisite_guides": [],
            "final_output": state["final_output"] + "\n" + "\n".join(section_lines),
        }

    plan: PrerequisitePlan = prerequisite_planner_agent.run_sync(
        f"[전체 학습 주제]\n{doc_subject}\n\n"
        f"[학생의 약점 개념 목록]\n{', '.join(weak_concepts)}\n\n"
        f"위 약점 개념을 이해하기 위해 먼저 알아야 할 핵심 선수학습 개념(최대 {MAX_RECOMMENDATIONS}개)과 검색어를 도출하세요."
    ).output

    tavily = TavilyClient(api_key=tavily_key)
    retrieved_packages: list[dict] = []
    allowed_urls: set[str] = set()

    for item in plan.targets[:MAX_RECOMMENDATIONS]:
        query = f"{item.search_query} 개념 정의 기초 원리".strip()
        print(f"   🔎 Tavily 외부 검색 중: '{item.prerequisite_concept}' (검색어: {query})", flush=True)
        try:
            res = tavily.search(query=query, search_depth="basic", max_results=2)
            results = res.get("results", [])
        except Exception as e:
            print(f"   ⚠️ 검색 오류({item.prerequisite_concept}): {e}", flush=True)
            continue

        valid_hits = []
        for r in results:
            content = str(r.get("content") or "").strip()
            url = str(r.get("url") or "").strip()
            title = str(r.get("title") or "").strip()
            if content and url:
                allowed_urls.add(url)
                valid_hits.append({
                    "title": title,
                    "url": url,
                    "content": content[:600],
                })

        if valid_hits:
            retrieved_packages.append({
                "weak_concept": item.weak_concept,
                "prerequisite_concept": item.prerequisite_concept,
                "why_prerequisite": item.why_prerequisite,
                "search_results": valid_hits,
            })

    if not retrieved_packages:
        section_lines.append("- **외부 웹 검색에서 선수학습 개념에 대한 검증 가능한 자료를 찾지 못했습니다.**")
        return {
            "prerequisite_guides": [],
            "final_output": state["final_output"] + "\n" + "\n".join(section_lines),
        }

    fact_report: FactualPrerequisiteReport = prerequisite_fact_agent.run_sync(
        f"[학습 주제]\n{doc_subject}\n\n"
        f"[Tavily 외부 웹 검색 결과 (이 내용만 사용해 작성할 것)]\n"
        f"{json.dumps(retrieved_packages, ensure_ascii=False)}"
    ).output

    section_lines.append(f"**🗺️ 추천 학습 순서:** {fact_report.overall_learning_path}\n")

    guide_dicts: list[dict] = []
    for idx, g in enumerate(fact_report.guides, 1):
        verified_url = g.source_url.strip()
        if verified_url not in allowed_urls and idx - 1 < len(retrieved_packages):
            verified_url = retrieved_packages[idx - 1]["search_results"][0]["url"]

        g_dict = g.model_dump()
        g_dict["source_url"] = verified_url
        guide_dicts.append(g_dict)

        section_lines.append(
            f"### {idx}. 선수개념: **{g.prerequisite_concept}** *(보완 약점: `{g.weak_concept}`)*\n"
            f"- **🔗 왜 먼저 알아야 하나요?** {g.why_prerequisite}\n"
            f"- **📘 개념 설명 (검색 팩트 기반):** {g.factual_explanation}\n"
            f"- **📌 검색 원문 핵심 근거:** *\"{g.quoted_evidence}\"*\n"
            f"- **🌐 출처:** [{g.source_title}]({verified_url})\n"
        )

    print(f"▶ [선수학습 개념 노드 완료] 검증된 선수개념 가이드 {len(guide_dicts)}개 출력", flush=True)
    return {
        "prerequisite_guides": guide_dicts,
        "final_output": state["final_output"] + "\n" + "\n".join(section_lines),
    }


def recommend_courses_node(state: StudyAgentState) -> dict:
    """[Node 5-B - 답안 제출 시 자동 출력] 사전 임베딩된 ChromaDB(BAAI/bge-m3) 기반 K-MOOC 강좌 추천 (최대 5건)"""
    grading = state.get("grading_summary", {})
    weak_concepts: list[str] = grading.get("weak_concepts") or state.get("main_topics", [])

    wrong_details = [d for d in grading.get("details", []) if not d.get("is_correct")]
    wrong_summary_str = (
        ", ".join([f"{d['question_no']}번({d['concept_tag']})" for d in wrong_details])
        if wrong_details
        else "오답 없음 (전 문항 정답 — 핵심 주제 심화 강좌 추천)"
    )

    print("🎓 [강의 자동 추천 노드 실행] 사전 임베딩된 ChromaDB에서 K-MOOC 강좌 검색 중...", flush=True)
    courses = kmooc_retriever.search(weak_concepts, top_k=MAX_RECOMMENDATIONS)

    course_report: CourseRecommendationReport | None = None
    if courses:
        course_report = course_reason_agent.run_sync(
            f"[채점 결과 요약]\n{wrong_summary_str}\n\n"
            f"[검색 대상 개념]\n{', '.join(weak_concepts)}\n\n"
            f"[검증된 K-MOOC 강좌 (최대 5건)]\n{json.dumps(courses, ensure_ascii=False, default=str)}"
        ).output

    section_lines = [
        "\n---\n",
        f"## 🎓 K-MOOC 맞춤 온라인 강좌 자동 추천 (ChromaDB {BGE_MODEL_NAME} 매칭 · {len(courses)}/{MAX_RECOMMENDATIONS}건)\n",
    ]
    if course_report:
        section_lines.append(f"> **🧭 강좌 추천 근거:** {course_report.overall_basis_summary}\n")

    if courses:
        for idx, c in enumerate(courses):
            r_item = course_report.reasons[idx] if (course_report and idx < len(course_report.reasons)) else None
            basis = r_item.data_basis if r_item else f"유사도 {c.get('semantic_score', 0):.3f}"
            why = r_item.recommendation_reason if r_item else "임베딩된 강좌 상세정보가 학습 개념과 부합합니다."
            section_lines.append(
                f"- **{idx + 1}. [{c.get('org_name', '기관미상')}] {c.get('name', '')}** | 교수: {c.get('professor', '-')} | {c.get('week', '-')}주차\n"
                f"  - 분류: {c.get('classfy_name', '-')} > {c.get('middle_classfy_name', '-')} · 이수증: {c.get('certificate_yn', '-')} *(유사도: {c.get('semantic_score', 0):.3f})*\n"
                f"  - 수강 링크: {c.get('url', '-')}\n"
                f"  - **💡 추천 근거 및 이유:** {basis} — {why}"
            )
    else:
        section_lines.append("- **해당 개념에 부합하는 K-MOOC 추천 강좌가 없습니다.**")

    print(f"▶ [강의 자동 추천 노드 완료] 매칭된 강좌 {len(courses)}건 출력", flush=True)
    return {
        "recommended_courses": courses,
        "final_output": state["final_output"] + "\n" + "\n".join(section_lines),
    }


def generate_learning_report_node(state: StudyAgentState) -> dict:
    """
    [Node 6 - 사용자 선택 실행] 프롬프트 엔지니어링(누적 성장 추이 + CoT + 대조 오개념 클리닉 + 파인만 비유 + Few-shot 처방표) 기반
    1:1 맞춤형 학습 진단 및 7일 복습 처방 리포트 생성 노드
    """
    grading = state.get("grading_summary", {})
    if not grading or "details" not in grading:
        msg = "⚠️ 먼저 [2]번 메뉴에서 10문제를 풀고 채점을 완료해 주세요. 채점 데이터를 바탕으로 7일 처방 리포트가 생성됩니다."
        return {"learning_report_markdown": msg, "final_output": msg}

    print("📋 [학습 처방 리포트 노드 실행] 누적 성취도 및 프롬프트 엔지니어링 기반 리포트 생성 중...", flush=True)

    wrong_details = [d for d in grading.get("details", []) if not d.get("is_correct")]
    prereq_guides = state.get("prerequisite_guides", [])
    courses = state.get("recommended_courses", [])
    quiz_history = state.get("quiz_history", [])

    history_compact = [
        {
            "attempt_no": h["attempt_no"],
            "total_score": h["total_score"],
            "correct_count": h["correct_count"],
            "weak_concepts": h["weak_concepts"],
            "mastered_concepts": h["mastered_concepts"],
            "persistent_weak": h["persistent_weak"],
        }
        for h in quiz_history
    ]

    prereq_summary = [
        {"prerequisite_concept": p["prerequisite_concept"], "weak_concept": p["weak_concept"]}
        for p in prereq_guides
    ]
    course_summary = [
        {"name": c.get("name", ""), "org_name": c.get("org_name", ""), "week": c.get("week", "-")}
        for c in courses
    ]

    report: PersonalizedLearningReport = learning_report_agent.run_sync(
        f"[학습 주제]\n{state.get('document_subject', '')}\n\n"
        f"[누적 응시 이력 (quiz_history)]\n{json.dumps(history_compact, ensure_ascii=False)}\n\n"
        f"[현재 회차 채점 요약]\n제 {grading.get('attempt_no', 1)}회차 | 점수: {grading.get('total_score', 0)}점 "
        f"(정답 {grading.get('correct_count', 0)}개 / 오답 {grading.get('wrong_count', 0)}개)\n"
        f"현재 약점 개념: {', '.join(grading.get('weak_concepts', []))}\n"
        f"이번에 극복한 개념: {', '.join(grading.get('mastered_concepts', [])) or '없음'}\n"
        f"반복 잔존 약점 개념: {', '.join(grading.get('persistent_weak', [])) or '없음'}\n\n"
        f"[현재 회차 오답 문항 상세 (학생 선택 보기 vs 실제 정답 보기 및 PDF source_quote)]\n"
        f"{json.dumps(wrong_details, ensure_ascii=False)}\n\n"
        f"[제공된 선수학습 개념 목록]\n"
        f"{json.dumps(prereq_summary, ensure_ascii=False)}\n\n"
        f"[추천된 K-MOOC 강좌 목록 (이 강좌명만 스케줄에 사용할 것)]\n"
        f"{json.dumps(course_summary, ensure_ascii=False)}"
    ).output

    lines = [
        f"## 📋 1:1 맞춤형 오답 클리닉 & 7일 학습 처방 리포트 (성취도: {report.mastery_grade})\n",
        f"> **🩺 컨설턴트 종합 소견:** {report.executive_summary}\n",
        f"- **📈 누적 학습 성장 추이 (1회차 ~ 제 {grading.get('attempt_no', 1)}회차):** {report.growth_trend_summary}\n",
        f"- **🧠 단계적 진단 근거 (Chain-of-Thought):** {report.cot_diagnostic_reasoning}\n",
        "### 🔬 오답 문항별 대조 오개념 교정 클리닉\n",
    ]

    if report.misconception_clinics:
        for clinic in report.misconception_clinics:
            lines.append(
                f"- **문제 {clinic.question_no}번 (`{clinic.concept_tag}`)**\n"
                f"  - **⚖️ 오답 vs 정답 대조 분석:** {clinic.contrastive_trap_analysis}\n"
                f"  - **💡 파인만 한 줄 비유:** {clinic.feynman_analogy}"
            )
    else:
        lines.append("- **전 문항을 정확히 해결하여 교정할 오개념이 없습니다! 아래 7일 심화 로드맵으로 학습을 확장해 보세요.**")

    lines.extend([
        "\n### 📅 7일 맞춤형 복습 및 강좌 연계 처방표\n",
        "| 일차 | 핵심 학습 목표 | 구체적 실행 미션 (PDF · 선수개념 · K-MOOC 연계) | 권장 시간 |",
        "| :---: | :--- | :--- | :---: |",
    ])

    for plan in report.seven_day_plan:
        lines.append(
            f"| **{plan.day_label}** | {plan.focus_theme} | {plan.concrete_action} | {plan.duration} |"
        )

    lines.append(f"\n> **💬 전담 코치 한마디:** {report.coach_closing_note}")

    report_md = "\n".join(lines)
    print("▶ [학습 처방 리포트 노드 완료] 누적 성장 추이 반영 1:1 리포트 생성 완료", flush=True)
    return {
        "learning_report_markdown": report_md,
        "final_output": report_md,
    }


# ------------------------------------------------------------------------------
# 7. 조건부 라우팅 함수 및 LangGraph 워크플로우 컴파일
# ------------------------------------------------------------------------------
def route_from_start(state: StudyAgentState) -> str:
    mode = state.get("mode", "summarize")
    if mode == "qa":
        return "pdf_qa_node"
    if mode == "quiz":
        return "generate_grounded_quiz_node"
    if mode == "grade_and_recommend":
        return "grade_quiz_node"
    if mode == "report":
        return "generate_learning_report_node"
    return "prepare_and_summarize_node"


def route_after_grading(state: StudyAgentState) -> str:
    correct_count = state.get("grading_summary", {}).get("correct_count", 0)
    if correct_count < PREREQ_PASS_THRESHOLD:
        print(
            f"↳ [자동 분기] {correct_count}문제 정답({PREREQ_PASS_THRESHOLD}문제 미만) -> "
            f"'prerequisite_concepts_node' -> 'recommend_courses_node' 순차 실행",
            flush=True,
        )
        return "prerequisite_concepts_node"

    print(
        f"↳ [자동 분기] {correct_count}문제 정답({PREREQ_PASS_THRESHOLD}문제 이상) -> "
        f"선수학습 생략, 바로 'recommend_courses_node' 실행",
        flush=True,
    )
    return "recommend_courses_node"


workflow = StateGraph(StudyAgentState)

workflow.add_node("prepare_and_summarize_node", prepare_and_summarize_node)
workflow.add_node("pdf_qa_node", pdf_qa_node)
workflow.add_node("generate_grounded_quiz_node", generate_grounded_quiz_node)
workflow.add_node("grade_quiz_node", grade_quiz_node)
workflow.add_node("prerequisite_concepts_node", prerequisite_concepts_node)
workflow.add_node("recommend_courses_node", recommend_courses_node)
workflow.add_node("generate_learning_report_node", generate_learning_report_node)

workflow.add_conditional_edges(
    START,
    route_from_start,
    {
        "prepare_and_summarize_node": "prepare_and_summarize_node",
        "pdf_qa_node": "pdf_qa_node",
        "generate_grounded_quiz_node": "generate_grounded_quiz_node",
        "grade_quiz_node": "grade_quiz_node",
        "generate_learning_report_node": "generate_learning_report_node",
    },
)

workflow.add_edge("prepare_and_summarize_node", END)
workflow.add_edge("pdf_qa_node", END)
workflow.add_edge("generate_grounded_quiz_node", END)

workflow.add_conditional_edges(
    "grade_quiz_node",
    route_after_grading,
    {
        "prerequisite_concepts_node": "prerequisite_concepts_node",
        "recommend_courses_node": "recommend_courses_node",
    },
)

workflow.add_edge("prerequisite_concepts_node", "recommend_courses_node")
workflow.add_edge("recommend_courses_node", END)
workflow.add_edge("generate_learning_report_node", END)

checkpoint_conn = sqlite3.connect(str(CHECKPOINT_DB_PATH), check_same_thread=False)
study_app = workflow.compile(checkpointer=SqliteSaver(checkpoint_conn))
