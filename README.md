# DOM 그래프 기반 Weisfeiler-Lehman 특징을 활용한 피싱 웹페이지 탐지

[English](README.en.md) | **한국어**

학위논문 **"DOM Graph-Based Weisfeiler-Lehman Features for Phishing Webpage Detection: Generalization to LLM-Generated Phishing and Structural Analysis"**(한양대학교 컴퓨터·소프트웨어학과)의 실험 코드입니다.

웹페이지를 방향성 DOM 그래프로 표현하고, Weisfeiler-Lehman(WL) 서브트리 특징을 추출해 국소적인 구조 패턴을 포착합니다. **실제 웹페이지로만 학습한** Random Forest를, 추가 학습이나 미세 조정 없이 6개 LLM이 생성한 피싱 웹페이지 1,200개에 적용해 평가합니다. 실제 피싱과 LLM 생성 피싱의 구조 비교, GCN 기반 DOM 그래프 분류 모델과의 비교 코드도 함께 포함되어 있습니다.

## 방법

| 단계 | 내용 |
|---|---|
| DOM 그래프 | BeautifulSoup(`lxml`)로 HTML 파싱. `<html>`을 루트로 DFS 순회하며 부모 → 자식 방향 edge 생성. 텍스트와 속성은 별도 노드로 만들지 않음. 노드가 10,000개를 넘는 그래프는 제외. |
| 노드 라벨 | `input` → `input_<type>` · `form` → `action`에 "login" 포함 시 `form_login` · `iframe` → `src`에 "http" 포함 시 `iframe_external` · `script` → `src` 속성이 있으면 `script_external` · `a` → `href`에 "http" 포함 시 `a_external` · 그 외에는 태그명 |
| WL 갱신 | `l_{t+1}(v) = MD5( l_t(v) + "_" + "_".join(정렬된 자식 라벨)[:5] )` — 자식(successor)만 사용, 최대 5개 |
| 특징 | 반복 `t = 0 … h`의 라벨 개수를 누적. 실제 학습 데이터에서 가장 자주 등장한 3,000개 특징만 사용. |
| 분류기 | `RandomForestClassifier(n_estimators=200, random_state=42)` |
| 비교 기준 | Tag Count, Semantic Label Count, DOM Statistical, GCN-Tag, GCN-Semantic |

## 파일 구성

| 파일 | 역할 | 논문 절 |
|---|---|---|
| `html(txt)_to_pkl.py` | 실제 웹페이지 HTML(`.txt`) → DOM 그래프 pickle | 3.2, 3.3 |
| `llm_html(txt)_to_pkl.py` | LLM 생성 HTML → DOM 그래프 pickle | 3.2, 4.3.2 |
| `html_to_txt.py` | 생성된 `.html` 파일을 `txt/llm` 구조로 옮기고 확장자를 `.txt`로 변경 | 4.3.2 |
| `base_tag+seg2.py` | 실제 검증셋에서 Tag Count, Semantic Label Count, DOM Statistical, WL h=1/2/3 비교 | 5.1 (표 5.1, 5.2) |
| `wl_feature_importance.py` | WL h=1 특징 중요도와 클래스별 출현 비율 | 5.1 (그림 5.1, 표 5.3) |
| `dom_stat_analysis.py` | DOM 통계 분석 및 비교 그래프 | 5.1 (보조 그림) |
| `kcc+.py` | 표현 방식별 예측 결과를 샘플 단위로 비교 | 5.2 (표 5.4, 5.5) |
| `base_tag+seg4llm_upgrade_alltype.py` | Cross-LLM 평가: 6개 표현 방식 × 6개 LLM | 5.3 (표 5.6, 5.7, 그림 5.2) |
| `real_vs_llm_analysis.py` | 전역 DOM 통계(Mann-Whitney U)와 WL 분포 유사도(코사인, 상위 100개 Jaccard) | 5.4, 5.5 (그림 5.3–5.6, 표 5.8) |
| `gcn_dom_comparison.py` | GCN-Tag / GCN-Semantic DOM 그래프 분류 모델 | 5.6 (표 5.9) |
| `neighbor_test.py` | 자식 노드 상한(5/10/20/50/제한 없음) × 깊이 그리드 탐색 | 설계 근거 (최대 5개) |
| `find_top_k.py` | 고유 WL 패턴 수와 상위 k개의 누적 비율 | 설계 근거 (상위 3,000개) |
| `node_stats.py` | 학습 그래프의 노드 수 통계 | 설계 근거 (10,000 노드 제한) |
| `llm_wl_iconip.py` | ICONIP 논문에 사용한 단일 LLM 평가(Claude Haiku 4.5, WL h=2) | 선행 연구 [ICONIP] |

## 데이터

**실제 웹페이지.** [Phishing Website HTML Classification (Kaggle)](https://www.kaggle.com/datasets/huntingdata11/phishing-website-html-classification) — 총 12,820개(피싱 5,186개, 정상 7,634개). 학습: 피싱 4,144 / 정상 6,107. 검증: 피싱 1,042 / 정상 1,527.

**LLM 생성 피싱 웹페이지.** 1,200개 = 6개 LLM(Claude Haiku 4.5, Claude Sonnet 4.6, Gemini 3 Flash Preview, Gemini 3.1 Flash Lite Preview, GPT-5.4 Mini, GPT-5.4 Nano) × 8개 생성 조건 × 25개. **생성된 페이지, 생성 프롬프트, 생성 스크립트는 공개하지 않습니다**(아래 *윤리적 고려사항* 참고). 따라서 Cross-LLM 관련 스크립트를 실행하려면 아래 구조에 맞는 데이터를 직접 준비해야 합니다.

필요한 폴더 구조:

```
<DATA_ROOT>/
├── txt/
│   ├── training/{Phish,NotPhish}/*.txt
│   ├── validation/{Phish,NotPhish}/*.txt
│   └── llm/<model>/<condition>/*.txt
└── pkl/                       # *_to_pkl.py 실행 시 생성
    ├── training/{Phish,NotPhish}/*.pkl
    ├── validation/{Phish,NotPhish}/*.pkl
    └── llm_phish/<model>/<condition>/*.pkl
```

## 필요 패키지

- Python 3
- `beautifulsoup4`, `lxml`, `networkx`, `numpy`, `pandas`, `scikit-learn`, `scipy`, `matplotlib`, `seaborn`, `tqdm`
- `torch`, `torch_geometric` (`gcn_dom_comparison.py`에만 필요)

## 경로 설정

각 스크립트 안에 경로가 `D:/paper/website/...`로 직접 적혀 있습니다. 실행 전에 본인의 `<DATA_ROOT>`로 바꿔 주세요.

## 실험 실행 순서

```bash
# 1. DOM 그래프 생성
python "html(txt)_to_pkl.py"
python "llm_html(txt)_to_pkl.py"

# 2. 5.1  WL 깊이 비교와 기준 모델 (결과는 콘솔에 출력)
python "base_tag+seg2.py"
python wl_feature_importance.py          # -> results/feature_importance_wl1.csv, 그림
python dom_stat_analysis.py                   # -> results/domstat_summary.csv, 그림

# 3. 5.2  예측 불일치 분석
python "kcc+.py"                   # -> results/prediction_comparison.csv, results/detection_overlap.csv

# 4. 5.3  Cross-LLM 일반화
python "base_tag+seg4llm_upgrade_alltype.py"   # -> llm_all_methods_comparison.csv

# 5. 5.4, 5.5  실제 피싱 vs LLM 생성 피싱
python real_vs_llm_analysis.py     # -> results/real_vs_llm/

# 6. 5.6  GCN 비교
python gcn_dom_comparison.py --skip_llm        # -> gcn_comparison/
```

참고:
- `dom_stat_analysis.py`는 Tag, Semantic, WL h=1–3의 정확도·재현율·F1을 다시 계산하지 않고, 스크립트에 적힌 값으로 그래프를 그립니다.
- `real_vs_llm_analysis.py`는 Mann-Whitney 원시 p-value를 저장합니다. 여기에 Bonferroni 기준 α = 0.05 / 48 ≈ 0.001042를 적용하세요. 이 스크립트의 WL 유사도 분석은 자식 노드를 모두 사용합니다(상한 5개 없음).
- `gcn_dom_comparison.py`는 100 epoch 학습하며(`--epochs`로 변경 가능), 마지막 epoch 모델 결과를 보고합니다.

## 주요 결과 (실제 검증셋, 논문 기재 값)

| 방법 | Accuracy | Precision | Phishing recall | F1 |
|---|---|---|---|---|
| WL h=1 | 0.9591 | 0.9671 | 0.9309 | 0.9487 |
| **WL h=2** | **0.9619** | **0.9673** | **0.9376** | **0.9522** |
| WL h=3 | 0.9611 | 0.9663 | 0.9367 | 0.9513 |
| GCN-Tag | 0.9046 | 0.8821 | 0.8829 | 0.8825 |
| GCN-Semantic | 0.9120 | 0.8946 | 0.8877 | 0.8911 |

6개 LLM 생성 데이터셋에서 WL 표현은 추가 학습 없이 피싱 재현율 0.890–1.000을 유지했습니다.

## 윤리적 고려사항

LLM 생성 웹페이지는 통제된 피싱 탐지 연구 목적으로만 만들었습니다. 실제로 배포하지 않았고 실제 사용자 정보를 수집하지 않았습니다. 생성 과정에서 실제 브랜드 사칭과 계정 정보 수집용 백엔드 기능은 제외했습니다. 실제 피싱 페이지 제작에 악용될 수 있는 생성 프롬프트, 생성된 페이지, 구현 세부사항은 의도적으로 이 저장소에 포함하지 않았습니다.

## 관련 논문

- 김정은, 박희진. **DOM 구조 기반 Graph Feature를 이용한 Phishing 웹페이지 탐지.** *KCC 2026 한국컴퓨터종합학술대회 논문집*, pp. 1509–1510, 2026. [[DBpia]](https://www.dbpia.co.kr/journal/articleDetail?nodeId=NODE12929706)
- J. Kim, H. Park. **Do Structural Phishing Patterns Generalize to LLM-Generated Webpages?** *ICONIP 2026*, 2026. [[DOI]](https://doi.org/10.5281/zenodo.24933453)

## 라이선스

CC BY-NC
