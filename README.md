# 大規模言語モデル講座2 2026 最終課題 RAG コンペティション

日本語 Wikipedia 配布コーパス（`bumbuboon/llm-course-final-2026`、49,043 記事・1,003,139 チャンク）を対象としたマルチホップ短答式 QA に対する RAG パイプライン、および自前追加学習（SFT・重み平均）ノートブック群をまとめたリポジトリです。

各質問に対し、回答テキスト（`answer`）と最も直接的な根拠チャンク ID（`chunk`）を JSON（`submission.json`）で出力します。Google Colab 無料版 Tesla T4 上で 180 分以内に完走する設計となっており、最終提出ノートブック [rag_submit_beam-B5.ipynb](rag_submit_beam-B5.ipynb) は T4 上で約 100 分で完走しています。

---

## リポジトリ構成

| ファイル | 種別 | 内容 |
|---|---|---|
| [rag_submit_beam-B5.ipynb](rag_submit_beam-B5.ipynb) | 推論（最終提出） | 最終提出用 RAG 推論ノートブック（`RUN_ID: 20261127_beam-B5`、Colab T4 約 100 分完走） |
| [rag_baseline.ipynb](rag_baseline.ipynb) | 推論（ベースライン） | 運営配布のベースラインノートブック（Step 7.2 / Step 8 は提出版でも無改変で維持） |
| [sft_train-s1-m3d-b.ipynb](sft_train-s1-m3d-b.ipynb) | 学習（読み手 SFT） | 読み手 SFT 1 段目（コメントアウト設定: `s1x`）および別枝（実行ログ: `s1x-m3d`、B5 未使用） |
| [sft_train_g3d.ipynb](sft_train_g3d.ipynb) | 学習（読み手 SFT） | 読み手 SFT 2 段目 A（`s1x-g3d`、18,618 例、A100） |
| [sft_train_g3dx.ipynb](sft_train_g3dx.ipynb) | 学習（読み手 SFT） | 読み手 SFT 2 段目 B（`s1x-g3dx`、25,418 例、A100、B5 の `RD_LLM` 兼 平均元） |
| [sft_average.ipynb](sft_average.ipynb) | 統合（重み平均） | 読み手モデルの重み平均（`0.70 × g3d + 0.30 × g3dx` → `g3d70-g3dx30`、Colab CPU、B5 の `GENERATOR`） |
| [sft_train_qgh2.ipynb](sft_train_qgh2.ipynb) | 学習（クエリ SFT） | 2 段目クエリ生成 SFT（コメントアウト設定: `qgh2`、実行ログ: `qgh2-jm1`、4,442 例、L4、B5 の `QUERY_LLM`） |
| [GEMINI.md](GEMINI.md) | 開発ガイド | コンペルール・制約・アーキテクチャ仕様をまとめた運用ガイド |

> [!NOTE]
> 学習データ生成ノートブック（`sft/v7/*.jsonl` を作成した `sft_data.ipynb` 等）、質問合成モデル `ReijiReijiReiji/qwen3.5-0.8b-qg` の学習ノートブック、および閲覧禁止の評価用質問ファイル `questions.json` は本リポジトリには含まれません。

---

## 推論パイプライン（[rag_submit_beam-B5.ipynb](rag_submit_beam-B5.ipynb)）

### 1. 1 段目検索（Hybrid Retrieval + Rerank）
- **使用リトリーバ（`RETRIEVERS = ['bm25', 'ruri', 'bge']`）**:
  - **BM25**（`bm25-sudachi-c`, `k1=1.2, b=0.75`）: 上位 200 件（`BM25_TOP_K = 200`）
  - **Ruri**（`cl-nagoya/ruri-v3-310m`, pooling: `mean`, L2 正規化）: 上位 50 件（`RURI_TOP_K = 50`）
  - **BGE-M3**（`BAAI/bge-m3`, pooling: `cls`, L2 正規化）: 上位 50 件（`BGE_TOP_K = 50`）
- **スコア統合**: Weighted RRF（`FUSION = 'wrrf'`, `RRF_K = 79`, `RRF_WEIGHTS = {'bm25': 1.71, 'ruri': 1.73, 'bge': 2.62}`）で上位 100 件（`FUSED_TOP_K = 100`）に統合。
- **リランク**: `cl-nagoya/ruri-v3-reranker-310m` で統合結果の上位 100 件（`RERANK_CANDIDATES = 100`）を再順位付けし、`RERANK_ALPHA = 0.44` で RRF スコアと線形ブレンド（各スコアを min-max 正規化）。同一記事チャンク上限は `MAX_PER_TITLE = 2`。

### 2. 2 段目検索（Multi-hop Retrieval & Query Generation）
- **クエリ生成（`QUERY_LLM`）**: `ReijiReijiReiji/qwen3.5-0.8b-hop2-query-qgh2-jm1` に 1 段目上位 5 チャンク（`HOP2_READ = 5`, `HOP2_READ_CHARS = 500`）を読ませ、コーパス内の記事タイトルに基づく Trie 制約付きビームサーチ（`HOP2_CONSTRAIN = True`, `HOP2_BEAMS = 5`, `HOP2_QUERIES = 2`）で 2 段目の検索クエリを生成。
- **中間読み取り ＆ 補助クエリ**: `RD_LLM`（`ReijiReijiReiji/qwen3.5-0.8b-rag-sft-s1x-g3dx`）による中間読み取り（`RD = True`, `RD_READ = 5`）に加え、比較表現・順位・記述パターン・見出し・引用・別名解決（`ALIAS = True`）等の補助クエリ・ルールを組み合わせて 2 段目検索とリランク（`HOP2_RERANK = 20`）を実施し、`HOP2_LAYOUT = "abab"` で 1 段目結果と統合して最終 10 チャンク（`CONTEXT_TOP_K = 10`）を構成。
- **ドラフト検証（`DRAFT = True`）**: 最終 10 チャンクに対して `RD_LLM` で回答候補を仮生成し、根拠チャンクの記事タイトル自体を回答と誤認しているケースを検出・順位調整（`draft_fix`）した上で `generation_inputs` を確定（Step 6.2 の `validate_generation_inputs` を通過）。

### 3. 回答生成（Step 7–8）
- 配布コードの **Step 7.2**（`VLLMGenerator`, `answer_schema`, `parse_answer`）および **Step 8**（回答生成ループ・`submission.json` 出力）は一切改変せずそのまま使用。
- `GENERATOR` に重み平均モデル `ReijiReijiReiji/qwen3.5-0.8b-rag-sft-s1x-g3d70-g3dx30` を指定し、vLLM（`temperature = 0.0`, `top_p = 0.75`, `max_model_len = 8192`, `dtype = "float16"`, `enforce_eager = True`, `enable_thinking = False`, `use_structured_outputs = True`, `GEN_BATCH_SIZE = 10`, `SEED = 42`）で推論し、`submission.json` を生成。

---

## モデル系譜と学習手法

### モデル系譜

```text
Qwen/Qwen3.5-0.8B @ 2fc06364715b967f1860aea9cf38778875588b17（公式固定ベースモデル）
  │
  ├── [読み手系] sft_train-s1-m3d-b.ipynb（コメントアウト設定: train_s1x.jsonl）
  │     ▼
  │   ReijiReijiReiji/qwen3.5-0.8b-rag-sft-s1x @ 03be745af8a1a361fa5f98dddde228dd901fb738
  │     ├── sft_train-s1-m3d-b.ipynb（実行ログ: train_m3d.jsonl, 7,621例, L4）
  │     │     → ...-s1x-m3d @ bd0c44ecb42d7a6ea35da01b398c4d67f4e1fe9c（別枝・B5 未使用）
  │     ├── sft_train_g3d.ipynb（train_g3d.jsonl, 18,618例, A100）
  │     │     → ...-s1x-g3d @ 23dab13a0dcc3c99c2d7cf44c59ca031250c85c4 ──┐ (weight 0.70)
  │     └── sft_train_g3dx.ipynb（train_g3dx.jsonl, 25,418例, A100）   │
  │           → ...-s1x-g3dx @ dda33f2be90fba49ba5d1ff9a08b8a8f20bb1ed8 ─┼─→ [B5: RD_LLM]
  │                                                                     │ (weight 0.30)
  │                                    [sft_average.ipynb (Colab CPU)]  ▼
  │           → ...-s1x-g3d70-g3dx30 @ 0fb98222ec1423f504d78d8b9957b5b672bef00f → [B5: GENERATOR]
  │
  └── [クエリ生成系] sft_train_qgh2.ipynb（コメントアウト設定: query_train_qgh2.jsonl）
        ▼
      ReijiReijiReiji/qwen3.5-0.8b-hop2-query-qgh2 @ 61565c14ed5b47e1bb763d6f7d6c6d7462c79d30
        │  sft_train_qgh2.ipynb（実行ログ: query_train_jm1.jsonl, 4,442例, L4）
        ▼
      ReijiReijiReiji/qwen3.5-0.8b-hop2-query-qgh2-jm1 @ 7c509122d1a10022f297dfe1f2cf1f8df708726c → [B5: QUERY_LLM]
```

### 自前開発モデル一覧

| モデル ID (`ReijiReijiReiji/...`) | revision (commit SHA) | B5 での役割 | 対応ノートブック | 学習データ・件数・実行環境 |
|---|---|---|---|---|
| `qwen3.5-0.8b-rag-sft-s1x` | `03be745af8a1a361fa5f98dddde228dd901fb738` | 読み手系 1 段目親モデル | [sft_train-s1-m3d-b.ipynb](sft_train-s1-m3d-b.ipynb)（コメント設定） | `train_s1x.jsonl` / Colab GPU |
| `qwen3.5-0.8b-rag-sft-s1x-m3d` | `bd0c44ecb42d7a6ea35da01b398c4d67f4e1fe9c` | 未使用（別枝） | [sft_train-s1-m3d-b.ipynb](sft_train-s1-m3d-b.ipynb) | `train_m3d.jsonl` (7,621 例) / Colab L4 |
| `qwen3.5-0.8b-rag-sft-s1x-g3d` | `23dab13a0dcc3c99c2d7cf44c59ca031250c85c4` | 重み平均元 (`0.70`) | [sft_train_g3d.ipynb](sft_train_g3d.ipynb) | `train_g3d.jsonl` (18,618 例) / Colab A100 |
| `qwen3.5-0.8b-rag-sft-s1x-g3dx` | `dda33f2be90fba49ba5d1ff9a08b8a8f20bb1ed8` | `RD_LLM` ＆ 重み平均元 (`0.30`) | [sft_train_g3dx.ipynb](sft_train_g3dx.ipynb) | `train_g3dx.jsonl` (25,418 例) / Colab A100 |
| `qwen3.5-0.8b-rag-sft-s1x-g3d70-g3dx30` | `0fb98222ec1423f504d78d8b9957b5b672bef00f` | `GENERATOR`（最終回答生成） | [sft_average.ipynb](sft_average.ipynb) | Weight Averaging（追加学習なし）/ Colab CPU |
| `qwen3.5-0.8b-hop2-query-qgh2` | `61565c14ed5b47e1bb763d6f7d6c6d7462c79d30` | クエリ生成系 1 段目親モデル | [sft_train_qgh2.ipynb](sft_train_qgh2.ipynb)（コメント設定） | `query_train_qgh2.jsonl` / Colab GPU |
| `qwen3.5-0.8b-hop2-query-qgh2-jm1` | `7c509122d1a10022f297dfe1f2cf1f8df708726c` | `QUERY_LLM`（hop2 クエリ生成） | [sft_train_qgh2.ipynb](sft_train_qgh2.ipynb) | `query_train_jm1.jsonl` (4,442 例) / Colab L4 |

### 配布モデル一覧（B5 使用分）

| 用途 | モデル ID | 固定 revision |
|---|---|---|
| エンコーダ（Dense） | `cl-nagoya/ruri-v3-310m` | `18b60fb8c2b9df296fb4212bb7d23ef94e579cd3` |
| エンコーダ（Dense） | `BAAI/bge-m3` | `5617a9f61b028005a4858fdac845db406aefb181` |
| リランカー（Cross-Encoder） | `cl-nagoya/ruri-v3-reranker-310m` | `2c23c61a90583f0348880a2ffb2d7fd29e2d14f1` |
| ベース LLM | `Qwen/Qwen3.5-0.8B` | `2fc06364715b967f1860aea9cf38778875588b17` |

### 学習・マージ手法の要点
- **LoRA SFT**: 言語部（`model.language_model.layers.*`）の線形層 150 箇所に対し LoRA（`r=16, alpha=32, dropout=0.05`）を適用し、`fp16` autocast + `GradScaler` で completion（JSON 出力またはクエリ）部分の損失のみを最適化（`LR=1e-4`, `GRAD_ACCUM=16`, Cosine decay）。
- **外科的マージと同一性検証**: ベースモデルのスナップショットを複製し、LoRA を当てた 150 テンソルのみ $W + \frac{\alpha}{r} B A$ を加算して `fp16` で保存。全 488 テンソルのキー・shape・`model.visual.*` 重み、および `config.json`・トークナイザ・`chat_template` 等のバイト一致を自動検証した上でアップロードしています。
- **Trie 候補選択損失（`qgh2-jm1`）**: 2 段目クエリ生成の追加学習では `SELECT_LOSS_WEIGHT = 1.0` を設定し、推論時の記事タイトル Trie 制約と同じ候補集合上でのクロスエントロピー損失を併用しています。
- **重み平均（Weight Averaging）**: [sft_average.ipynb](sft_average.ipynb) にて、共通親モデル `s1x` から派生した `g3d`（0.70）と `g3dx`（0.30）の差分重み（150 テンソル）を `fp32` で加重平均し `fp16` として 1 本のモデルに統合しています。

---

## Google Colab での実行方法

### 動作環境
- **プラットフォーム**: Google Colab（ランタイムバージョン `2026.07`）
- **ハードウェア要件**:
  - 推論（[rag_submit_beam-B5.ipynb](rag_submit_beam-B5.ipynb)）: 無料版 **Tesla T4**（180 分以内完走）
  - 学習（`sft_train_*.ipynb`）: **T4 / L4 / A100**
  - 重み平均（[sft_average.ipynb](sft_average.ipynb)）: **CPU ランタイム**で実行可能

### 事前準備
1. **Google Colab シークレット**の登録（「ノートブックからのアクセス」を有効化）:
   - `HF_READ_TOKEN`: 推論時の配布データセット（`bumbuboon/llm-course-final-2026`）および自前開発モデル取得用トークン（ノートブック内で `os.environ["HF_TOKEN"]` にも設定されます）
   - `HF_WRITE_TOKEN`: 学習済み・平均済みモデルの Hugging Face 非公開リポジトリへの読み書き用トークン
2. **Google Drive 作業ディレクトリ**:
   - `MyDrive/LLM講座最終コンペ_work` を使用します（未作成時は自動作成）。推論用の `questions.json` は初回実行時に Hugging Face から自動取得・保存されるため手動配置は不要です。学習時は `sft/v7/` 配下に学習データ（`*.jsonl`）を配置します。

### 実行手順
- **推論（提出用 `submission.json` 生成）**:
  1. [rag_submit_beam-B5.ipynb](rag_submit_beam-B5.ipynb) を Google Colab（T4）で開く。
  2. **Step 0**（`[step0.1 setup-install]`）を実行して固定版ライブラリ（`torch==2.11.0`, `vllm==0.26.0+cu129` 等）をインストールした後、指示に従い **ランタイムを再起動** する。
  3. **Step 1 以降**を上から順に最後まで実行する。完了後、`MyDrive/LLM講座最終コンペ_work/20261127_beam-B5/` に `submission.json`・`retrieval_config.json`・`generation_config.json` が出力される。
- **追加学習・重み平均**:
  1. 各 `sft_train_*.ipynb` を Colab GPU（T4 / L4 / A100）で開き、Step 0 実行後にランタイムを再起動して Step 1 以降を順次実行（最後のセルで `PASS` と commit SHA が出力されることを確認）。
  2. 重み平均を行う場合は [sft_average.ipynb](sft_average.ipynb) を Colab（CPU 可）で上から順に実行し、`PASS` と統合モデルの commit SHA を確認する。

---

## 使用データセット・ライセンス・帰属表記

本リポジトリのモデル開発・推論では以下の配布物・公開データセット・ベースモデルを使用しています（再配布を伴わない学習利用を含む帰属表示）。

- **配布チャンク集合（`bumbuboon/llm-course-final-2026`）**: 日本語 Wikipedia 由来（49,043 記事・1,003,139 チャンク） — [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- **cl-nagoya/auto-wiki-qa** ([https://huggingface.co/datasets/cl-nagoya/auto-wiki-qa](https://huggingface.co/datasets/cl-nagoya/auto-wiki-qa)) is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).  
  Modified: filtered and reformatted for training.
- **JSQuAD (JGLUE)** ([https://github.com/yahoojapan/JGLUE](https://github.com/yahoojapan/JGLUE)) is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).  
  Modified: filtered and reformatted for training.
- **JaQuAD** ([https://github.com/SkelterLabsInc/JaQuAD](https://github.com/SkelterLabsInc/JaQuAD)) is licensed under [CC BY-SA 3.0 Unported](https://creativecommons.org/licenses/by-sa/3.0/).  
  Modified: filtered and reformatted for training.
- **JEMHopQA** ([https://github.com/aiishii/JEMHopQA](https://github.com/aiishii/JEMHopQA)) is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).  
  Modified: filtered and reformatted for training.
- **ベースモデル**: `Qwen/Qwen3.5-0.8B` — Apache-2.0
- **合成データ**: `Qwen/Qwen3.5-0.8B` の自前派生モデル `ReijiReijiReiji/qwen3.5-0.8b-qg` を用いて配布チャンクから生成

---

## ルール遵守事項

- **質問データの秘匿**: `questions.json` の閲覧・統計解析・外部サービス／コーディングエージェントへの入力、および本リポジトリへの同梱を行わないこと。
- **外部 LLM API の禁止**: 推論・学習データ作成・選別・評価のいずれにも OpenAI / Anthropic / Google 等の外部 LLM API を使用しないこと。
- **Colab 上での手動実行**: すべてのデータ処理・モデル学習・統合・推論は、自動委任せず受講者自身の手で Google Colab 上にて実行すること。
- **配布チャンクの固定**: 配布 Wikipedia チャンクの本文・分割範囲は一切変更・追加・削除しないこと。
- **モデル構造の不変**: LoRA は学習中の一時モジュールにとどめ、最終提出・利用モデルは元モデル（`Qwen/Qwen3.5-0.8B`）と同一構造にマージすること。
- **推論必須領域の保護**: 配布ノートブックの **Step 7.2** および **Step 8** は改変せず、出力された `submission.json` を直接手動編集しないこと。
