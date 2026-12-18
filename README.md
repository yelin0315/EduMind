# 🎓 EduMind - AI 시대의 스스로 학습 에이전트

> AI를 커닝 도구로 쓸 것인가, 내 지식을 단단하게 키우는 1:1 러닝메이트로 쓸 것인가?

공부할 PDF를 올리면 핵심 개념 요약부터 원문 근거 Q&A, 10문제 진단, 약점 보완, K-MOOC 강좌 추천, 7일 학습 처방까지 이어 주는 자기주도 학습 에이전트입니다.

<img src="docs/images/architecture.png" width="720" alt="EduMind 시스템 아키텍처" />

- **기간**: 2026.11.01 ~ 2026.11.18
- **개발**: 박예린
- **기술**: Python, LangGraph, PydanticAI(gpt-5-nano), LangChain, FAISS, ChromaDB, BAAI/bge-m3, Tavily, Streamlit, Google Colab
- **자료**: [발표 자료](EduMind_AI_%EC%8B%9C%EB%8C%80%EC%9D%98_%EC%9E%90%EA%B8%B0%EC%A3%BC%EB%8F%84_%ED%95%99%EC%8A%B5_%EC%97%90%EC%9D%B4%EC%A0%84%ED%8A%B8_%EB%B0%95%EC%98%88%EB%A6%B0.pdf)

## 기획 의도

AI로 답을 받아 적는 부정행위가 여러 시험에서 잇따라 적발되고 있습니다. AI가 대신 답해 주는 시대일수록 근거를 확인하고 약점을 채워 가며 내 지식을 만드는 공부 방식이 필요하다고 보고 직접 만들었습니다.

## 주요 기능

- **요약 노트**: PDF를 Markdown으로 바꿔 제목 단위로 나눈 뒤 핵심 개념을 정리
- **원문 근거 Q&A**: 질문과 가까운 PDF 청크만 근거로 답하고, 없으면 "찾을 수 없음"으로 안내
- **10문제 진단**: PDF 본문에서만 출제하고, 재응시하면 직전 약점 개념을 집중 출제
- **선수개념 · 강좌 추천**: 6문제 미만이면 Tavily로 선수개념을 찾고, 약점에 맞는 K-MOOC 강좌를 추천
- **7일 학습 처방**: 누적 성장 추이를 반영한 오답 클리닉과 복습 계획
- **세션 이어하기**: 재업로드 없이 요약과 응시 이력을 그대로 복원

## 동작 구조

```mermaid
flowchart LR
    A["PDF"] --> B["요약"] --> C["Q&A · 10문제 출제"] --> D["채점"]
    D -- "6문제 미만" --> E["선수개념 (Tavily)"] --> F["강좌 추천 (ChromaDB)"]
    D -- "6문제 이상" --> F
    F --> G["7일 처방 리포트"]
```

LangGraph가 `mode` 값으로 노드를 고르고 정답 수로 분기합니다. 각 노드의 PydanticAI 에이전트는 스키마로 고정된 결과만 돌려줍니다.

## 강좌 데이터 구축

| 항목 | 결과 |
| --- | --- |
| K-MOOC 강좌상세정보 API 원본 | 8,923건 |
| 중복 제거 후 ChromaDB 저장 | 3,738건 (bge-m3, 1,024차원) |
| 상세정보 포함 강좌 | 3,710건 (99.3%) |
| 추천 기준 | 코사인 유사도 0.45 이상, 최대 5건 |

## 핵심 문제 해결

**LLM이 채점을 틀리거나 없는 출처를 지어내면 어떻게 할까?**

LLM에는 답안을 읽어 정리하는 일만 맡기고, 정답 판정은 Python이 합니다. 선수개념 설명에 붙는 출처 URL도 실제 검색 결과에 있는 주소인지 코드로 한 번 더 확인합니다.

```python
is_correct = (user_num == correct_num)  # 정답 판정은 코드로
```

```python
if verified_url not in allowed_urls:    # 검색 결과에 없는 URL이면 실제 검색 URL로 교체
    verified_url = retrieved_packages[idx - 1]["search_results"][0]["url"]
```

## 저장소 구성

| 파일 | 내용 |
| --- | --- |
| [app.py](app.py) | Streamlit 화면 (요약 · Q&A · 퀴즈 · 처방 · 성장 기록) |
| [edumind_core.py](edumind_core.py) | 에이전트 본체 (LangGraph · PydanticAI · RAG · ChromaDB) |
| [colab_run.py](colab_run.py) | Colab 실행 셀 |
| [requirements.txt](requirements.txt) | 필요 라이브러리 |

## 설치 및 실행

ChromaDB(`chroma_kmooc_db`)와 API 키는 저장소에 포함하지 않았습니다. `.env.example`을 참고해 `.env`에 `OPENAI_API_KEY`, `TAVILY_API_KEY`를 넣고 `chroma_kmooc_db` 폴더를 준비해야 합니다.

**Google Colab (권장, T4 GPU)**: Drive의 `내 드라이브/산대특/` 폴더에 아래 세 가지를 넣습니다. 그다음 새 셀에 `colab_run.py` 내용을 붙여 넣어 실행하고, 출력되는 주소로 접속합니다.
- 이 저장소의 파일 (`edumind_ui/` 폴더)
- `.env`
- `chroma_kmooc_db/`

**로컬 PC**

```bash
git clone https://github.com/yelin0315/EduMind.git
cd EduMind
pip install -r requirements.txt
cp .env.example .env     # 키 입력 (Windows: copy .env.example .env)
mkdir data               # data/ 안에 chroma_kmooc_db 폴더 복사
streamlit run app.py     # http://localhost:8501
```

## 한계와 다음 단계

- 서울도서관 도서 API로 책도 추천하려 했지만, 책 제목이 일반 웹 문서와 섞여 크롤링이 필요해 보류했습니다.
- 문항 수와 난이도를 학습자가 직접 고를 수 있게 할 계획입니다.
- 선수개념 검색에 신뢰 도메인 필터를 적용할 계획입니다.
