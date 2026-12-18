# 🎓 EduMind — AI 시대의 스스로 학습 에이전트

> AI를 커닝 도구가 아닌 **1:1 러닝메이트**로.
> PDF 한 권으로 요약 → 질의응답 → 10문제 진단 → 약점 보완 → 강좌 추천 → 7일 학습 처방까지 이어지는 자기주도 학습 에이전트입니다.

<img src="docs/images/architecture.png" width="720" alt="EduMind 시스템 아키텍처" />

## 개요

| 항목 | 내용 |
|---|---|
| 개발 기간 | 2026.11.01 ~ 2026.11.18 |
| 개발 인원 | 1명 (박예린) |
| 자료 | [발표 자료 (PDF)](EduMind_AI_%EC%8B%9C%EB%8C%80%EC%9D%98_%EC%9E%90%EA%B8%B0%EC%A3%BC%EB%8F%84_%ED%95%99%EC%8A%B5_%EC%97%90%EC%9D%B4%EC%A0%84%ED%8A%B8_%EB%B0%95%EC%98%88%EB%A6%B0.pdf) |
| 주요 기술 | LangGraph · PydanticAI(gpt-5-nano) · LangChain RAG(FAISS) · ChromaDB · bge-m3 · Tavily · Streamlit |

## 주요 기능

- **요약 노트**: PDF를 Markdown으로 변환한 뒤 제목 단위로 나눠 핵심 개념을 정리합니다.
- **PDF 질의응답**: FAISS RAG로 원문 근거를 찾아 답하고, 문서에 없는 내용은 "찾을 수 없음"으로 안내합니다.
- **10문제 진단**:
  - PDF 본문에서만 출제합니다.
  - 정답 판정은 LLM이 아니라 Python이 합니다.
  - 재응시하면 직전 약점 개념을 집중해서 냅니다.
- **조건부 선수학습**: 6문제 미만이면 Tavily 검색으로 선수개념을 찾고, 출처 URL을 검증해서 보여 줍니다.
- **K-MOOC 강좌 추천**: 미리 임베딩한 K-MOOC 강좌 3,738건(ChromaDB)에서 약점 개념과 유사도가 0.45 이상인 강좌를 추천합니다.
- **학습 처방 리포트**: 누적 성장 추이를 바탕으로 오답 클리닉과 7일 복습 계획을 만듭니다.
- **세션 이어하기**: LangGraph SqliteSaver로 학습 이력을 저장해 이전 세션을 그대로 복원합니다.

## 구조

```
EduMind/
├─ app.py              # Streamlit 화면 (세션 선택 · 요약 · Q&A · 퀴즈 · 처방 · 성장 기록)
├─ edumind_core.py     # 에이전트 본체 (LangGraph 그래프 · PydanticAI 에이전트 · RAG · ChromaDB)
├─ colab_run.py        # Colab 실행 셀
├─ requirements.txt
└─ .env.example
```

## 설치 및 실행

> ChromaDB(`chroma_kmooc_db`)와 API 키는 저장소에 포함하지 않습니다. 실행하려면 직접 준비해야 합니다.

**1. 준비물**
- `.env`: `.env.example`을 참고해 `OPENAI_API_KEY`, `TAVILY_API_KEY`를 입력합니다.
- `chroma_kmooc_db/`: 미리 임베딩한 K-MOOC 강좌 DB입니다.

**2-A. Google Colab (권장, T4 GPU)**
1. Drive의 `내 드라이브/산대특/` 폴더에 다음을 넣습니다.
   - 이 저장소의 파일들(`edumind_ui/` 폴더)
   - `.env`
   - `chroma_kmooc_db/`
2. 새 노트북 셀에 `colab_run.py` 내용을 붙여 넣고 실행합니다.
3. 마지막에 출력되는 주소로 접속합니다.

**2-B. 로컬 PC**
```bash
git clone https://github.com/yelin0315/EduMind.git
cd EduMind
pip install -r requirements.txt
cp .env.example .env              # 키 입력 (Windows: copy .env.example .env)
mkdir data                        # data/ 안에 chroma_kmooc_db 폴더 복사
streamlit run app.py              # http://localhost:8501
```
