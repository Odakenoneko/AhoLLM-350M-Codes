# 350M 日本語LLM — 実行プロジェクト

設計書: `../350M_ja_llm_scratch_design.md` / データ計画: `../350M_ja_llm_dataset_examples.md`
作業ルート: `<workspace>`（WSL2からは `<workspace>`）

> 📋 **レポートは1日1ファイル・命名は `YYYY-MM-DD_day<N>_report.md`**（N=−1,0,1…）。最新 = [`reports/2026-12-08_day6_report.md`](reports/2026-12-08_day6_report.md)（Day 6：HFへアップロード完了・非公開テスト通過）
> 過去: [Day 5](reports/2026-12-07_day5_report.md)（partial RoPEカスタム実装・GGUF化・ライセンス棚卸し） / [Day 2](reports/2026-12-04_day2_report.md)（本走完了・SFT・v1.0書き出し） / [Day 1](reports/2026-12-03_day1_report.md)（T1/T2判定＝T2採用・効率ベンチ・DataTrove） / [Day 0](reports/2026-12-02_day0_report.md)（2GPU復活・パイロット・250W制限） / [Day −1](reports/2026-12-01_day-1_report.md)（DL・トークナイザ・落とし穴#1〜14）

---

## 環境実測（2026-12-01）

| 項目 | 実測値 | 判定 |
|---|---|---|
| GPU | RTX A6000 ×2（driver 621.24 / CUDA UMD 13.5） | ○ |
| VRAM | 各49GB（**ローカルAI・Studio終了済み → 使用量1.5GB/台に解放**・2026-12-01夜） | ○ |
| WSL | WSL 2.7.11 / Ubuntu 24.04 LTS（既定: Unslloth-Engines-d1b1e415）/ Python 3.12.3 | ○ |
| WSL内 GPU | **2026-12-02に2台認識を復活**（NVIDIA Control Panelで「SLIの無効化」→`wsl --shutdown`）。torch count=2・両GPU matmul OK・`env_check.sh` 全PASS | ○（Day 0レポート§3） |
| WSL CUDAドライバ shim | `/usr/lib/wsl/lib/libcuda.so.1` 存在（620.73.02・古版） | ⚠ |
| torch | WSL venvに **2.15.0+cu132 導入済み**（cuda.is_available=True・GPU0で実計算OK） | ○ |
| ハードウェア | HF.co 接続 OK（HTTP/2 200） | ○ |
| Dドライブ空き | 559GB / WSL ext4 (/) 空き 947GB | ○（1TB制約内） |

### GPU運用方針（2026-12-01）

- **平常時**: ローカルLLM（`llama-server.exe` / Unslloth Studio）が両GPUを約34.5GBずつ占有して**いてよい**。準備工程（データDL・トークナイザ学習・DataTrove処理）はCPU/IO中心なので並行して進める。
- **学習時（Day 0 パイロット〜）**: ローカルLLMを停止してGPUを解放する（2026-12-01夜に実施済み・Studioも終了）。
- **Day-0必須ゲート（更新）**: ① ローカルAI/Studio停止（済） → ② **SLI無効化済み（2026-12-02）** → ③ `wsl --shutdown` → ④ `bash scripts/env_check.sh` で **GPU×2 + torch×2 が全PASS** してからパイロットへ（**達成済み**）。
  - 原因は driver 621.x + NVLinkリンク構成の既知リグレッション。再起動・`wsl --update`・管理者権限の`nvidia-smi -r`では直らず、コントロールパネルの「SLIの無効化」で即復活（Day 0レポート）。
  - **CUDA順が入れ替わった**: `cuda:0`=PCI 03:00.0(UUID `e740f53f…`, 旧・不可視)、`cuda:1`=PCI 04:00.0(`ab1655c6…`, 旧・可視)。ordinalで決め打ちせず `gpu_identity.py` で確認。
  - `env_check.sh` はシステム`python3`を見るバグを修正し、venvのtorchを参照するよう修正済み。

### その他のブロッカー

- **WSL Python環境**: 未構築。venv をどこに作るか要方針確認（プロジェクト内 vs WSL ext4）。

### 設計書との既知の論点

- 設計書§5は「データはWSL内ext4に置く（NTFS経由mmapは極端に遅い）」。本プロジェクトは作業ディレクトリ制約でNTFSマウント上に置くため、**学習前に ext4 (`~/data`) へコピー or シンクリンク**する判断が必要。パイロット1hで実測判定する（`scripts/env_check.sh` にmmap速度テスト同梱）。

---

## 進行チェックリスト（設計書§8カレンダー対応）

### Day −1（前半）: データDL開始　〔CPU/IO — ローカルLLM並行OK〕
- [x] WSL venv構築 `~/venvs/ja350m`（hf 2.5.0 + sentencepiece/fugashi/datatrove等 = PIP_PREP_DONE 2026-12-01）※torch系はDay 0前
- [x] `scripts/env_check.sh` 作成・実行（GPU項目のみローカルLLM解放後ゲート）
- [x] DL① `hotchpotch/fineweb-2-edu-japanese` sample_10BT → `data/raw/fw2edu` **完了**（140/140ファイル・35GB）※xet中断→`HF_HUB_DISABLE_XET=1`で復旧
- [x] DL② llm-jp-corpus v3 ja_wiki **完了**（NII GitLab全面500のためHFミラー `chatblanc-ciel/llm-jp-corpus-v3` 経由・14/14ファイル・3.3GB）※parquet再変換版。学習前に内容整合検証の要
- [x] DL③ 英語リプレイ **完了**（fineweb-edu CC-MAIN部分DL・6ファイル・14GB＝2019-43×3 + 2023-23×3）※トークン数実測はパッキング時
- [x] **DataTrove MinHash重複排除＋品質フィルタ完了（Day 1）**: 1,213,233docs → **1,206,473docs**（近傍重複6,760件除外）・6.19GB（≈3.26B tokens）を `data/main_txt_dedup/` に生成。`run_main.py` はこちらを参照。元データ `data/main_txt` は残置（Day 1レポート§4・落とし穴#22）

### Day −1（後半）: トークナイザ　〔CPU/IO — ローカルLLM並行OK〕 **✅ フル実行完了（2026-12-01 21:54）**
- [x] **スモークテスト成功**（2026-12-01・全工程134秒）→ 結果 `tokenizer/smoke/comparison.md`
  - 圧縮率: T1_mecab=1.2848 / **T2_raw=1.9396**、unk・汚いトークンともに双方0%（現状T2有利の方向性）
  - MeCab実働経路確定: `apt mecab-ipadic-utf8` + `fugashi.GenericTagger("-r /dev/null -d /var/lib/mecab/dic/ipadic-utf8")`（Day −1レポート§5.7）
- [x] codeソース解決・**シャード2個確保済み**（`data/raw/code/code_stack/` 244MB, chatblanc-cielミラー由来）
- [x] **リハ合格**（縮小caps 125MB→75秒、code経路含む全工程動作確認。成果物 `tokenizer/pretest/`）
- [x] **最終プリフライト通過**（`scripts/preflight_day1.sh`: OK=12/NG=0。入力140+14+6+2シャード・構文・依存・MeCab実働・空きRAM93GB/ext4 937G/D 456G・実行中プロセスなし）
- [x] **フル実行完了**（TOTAL=1678秒＝約28分・エラー0件）→ `tokenizer/{T1_mecab,T2_raw}.model` + `comparison.md`、ログ `logs/day1_full.log`
- [x] 圧縮率比較: **T1=1.2699 / T2=1.9020**、unk・汚いトークン双方0%。フルでもT2有利（方向はsmokeと同値）
- [x] **最終判定: T2を採用**（2026-12-03・8h runのbpb **1.299** vs T1 **1.466** ※2026-12-07再計算。旧値6.55/7.39はbytes側30MB打ち切りバグで絶対値のみ過大・判定不変・[`tokenizer/decision_8h.md`](tokenizer/decision_8h.md)）

### Day 0（2026-12-02）: パイロット／LRスキャン　〔1GPU→2GPU復活〕 **✅ 完了**
- [x] パイロット lr=1e-3（10M tokens）: **6,954 tok/s** / 809秒 / VRAM 21.85GB / val loss 10.588→7.273
- [x] LRスキャン lr=2e-3（10M tokens）: 4,230 tok/s / 829秒 / **val loss 7.159**（1e-3より改善）
- [x] **peak LR = 2e-3 に決定**（min_lr=2e-4・warmup10steps・WSDで本走へ）
- [x] **2GPU認識を復活**（NVIDIA Control Panelで「SLIの無効化」→`wsl --shutdown`。`env_check.sh` 全PASS・torch count=2）。**cuda順が入れ替わった**（`cuda:0`=PCI 03:00.0 / `cuda:1`=04:00.0）のでUUIDで確認すること
- [x] **落とし穴#19回避**: `run_pilot.py` の `sys.argv` 改変を削除（Fabric再起動が無限入れ子になるため。2GPUはFSDP(HYBRID_SHARD)）
- [x] 日付規則を統一: **12/1＝Day −1（DL・トークナイザ）、12/2＝Day 0（GPU実測・本走準備・判定ラン）**。以降は12/3＝Day 1（Day 0レポート）
- [x] **効率改善: torch.compile有効化で1.66倍速**（定常iter 547ms→330ms）。真因はpython3-dev不在→`apt-get install python3-dev`で解決（Day 0レポート）
- [x] **2GPUスループット実測**: 同一2M tokensで **1GPU 317s → 2GPU FSDP 152s（約2.1倍）**。DDP強制267sは不採用。※LitGPT表示のtok/sは条件間で矛盾するため使わない。**※後の効率ベンチで実効は 15,145 tok/s と判明し、3B外挿は≈55hに修正（30〜40hは楽観的すぎた）**
- [ ] 残る改善余地: Liger-Kernel・flash-attn・micro8/global128(+8%/VRAM27GB)
- [ ] 本走計画を実測値ベースに更新

### Day 0〜2: 本走　〔GPU〕 **✅ 完了（2026-12-04 09:54 JST）**
- [x] 2GPU準備完了（SLI無効化・FSDP 152s/2M tokens）
- [x] 本走データ準備: `scripts/prepare_main_data.py` → `data/main_txt`（6.50GB・train≈3.34B tokens・val 145MB・重複47万件除外・前処理済み`train/val/`あり）
- [x] **本走を2026-12-03 14:14 JSTに起動**（`logs/main_3b_v3.log`・プロセス生存・エラーなし）。**推定終了を 2026-12-04 10:00 JST に訂正**（2026-12-03 17:53時点で step≈4000/22,900・555M/3B tokens・残り16h07m）
  - **スループット実測 約42,500 tok/s**（CSV: 555,745,280 tokens / 13,075s）。当初の15,145 tok/s見積は2Mベンチの短い計測にcompile時間が乗っており楽観的すぎた。実step時間≈3.1s（778ms/iter×4iter/step）
  - つまり **200 steps = 約10分**（30分 intended より短い）だが、ckpt2.1GB×約114個＝**240GB**で空き397GBに対して余裕あり。厳密に30分にするなら restart が必要（詳細は判断待ち）
  - **ckptを最新1個だけに整理（2026-12-03 17:56・）**: 21個→**1個（`step-00004200`）**、ディスク397→**481GB空き**。再実行用 `bash scripts/keep_latest_ckpt.sh`。実行中プロセスは生存・影響なし。※最新1個のみなので、そのckptが壊れた場合は直前の状態に戻れない点は承認済み
  - 14:01の初回起動は `resume=True` なのにckpt無く `FileNotFoundError` で即死。`run_main.py` を `"auto"` に修正（落とし穴#20の適用漏れ）。14:14に再起動して正常
  - 設定: **T2確定**・3B tokens・peak LR 2e-3・min 2e-4・warmup10steps・**WSD=90%安定+10%decay**・2GPU FSDP・**micro8/global64（−7%）**・**ckpt 200 steps毎(約29分≒30分)**・`--resume`(auto)・データ=`data/main_txt_dedup`（3.26B tokens）・env_check全PASS・Dドライブ493GB空き
  - 容量見積: 実測1step≒8.65s。3B=約22,900 steps→約115 ckpt×2GB≒**230GB**。100 steps毎だと≒460GBで空き493GBに対して不足リスクがあるため200 stepsに変更（4.2Bでも約320GB）
  - 2026-12-02に一度停止しているがckpt未生成のためstep0から開始。前処理済みデータは残るのでTextFilesトークナイズはスキップされる
  - 古い成果物を整理（T1/T2の中間ckpt36個×2・ベンチout11個・DataTrove中間物・判定済みコーパス）。**175GB→493GB空き**。最終ckpt(`step-00003800`×2)・decision・ログ・全データは保持（`logs/cleanup_2026-12-03.log`）
  - 停止手順: `pkill -TERM -f 'run_main[.]py'`＋`pkill -TERM -f 'main_3b[.]sh'`（`[.]`を入れ自分を殺さないようにする）
- [x] **本走完了**: 3.0B tokens / 19h39m / **42,459 tok/s** / 最終val loss **3.098（bpb≈0.9888・2026-12-07再計算）** / LRはmin_lr(2e-4)までWSD decay完了
- [x] **Baseモデル = `out/main_3b_t2/final/lit_model.pth`**（config＋tokenizer同梱）。step-* 94個は削除し `final/` と直近1個のみ保持 → 477GB空き
- [ ] 3Bで切るか4.2Bへ伸ばすか（**完了したので次のrunの判断**）
- [ ] decay分岐 → 最終ckpt + EMA（本走でWSD decay済み。EMAは未実装）
- [x] **T1/T2判定ランを2GPUで並列開始（2026-12-02）**: `scripts/prepare_tok_arm.py` で同一20万ドキュメントの T1(MeCab 1.17GB)/T2(生 1.04GB) を作成 → `run_tok_t1.sh`(GPU0) と `run_tok_t2.sh`(GPU1) を**同一500Mトークン・LR2e-3・WSD**で起動（各約8h）
- [x] **GPU電力を250Wに制限**: 2GPU負荷中にWindowsが5回異常シャットダウン（Event 41、12:50/13:34/15:35/19:19/20:32）→電力不足と判断し `nvidia-smi -pl 250`。実測で **iter_time 0.321→0.351s（+9.2%）＝約8-9%減速**（SM 1185-1500MHz・温度83-86℃）。500M判定ラン≈5.9h／3B本走≈43hに延びるが、**両アーム同条件なのでT1/T2相対判定は無効化されない**。※再起動後も250Wは維持されていた（Day 1で実測・Day 0の「解除される」記述は訂正）（Day 0レポート§7）
  - **2026-12-02 13:00 再起動**: 実行中にWindowsが異常シャットダウン（12:50:54・Event 41/6008・理由`NIC compliance`）→WSLごと停止。ckpt無し(step<2000)のためstep0から再起動。**checkpointを500 steps毎に短縮し、`--resume`(auto)付きで再開**（`logs/tok_t{1,2}_v2.log`）。再び落ちても最新ckptから復帰可能
  - **2026-12-02 13:34にも再シャットダウン**（Event 41/172 `NIC compliance`）。スタンバイtimeoutはAC/DC共に0で原因不明（GPU温度31〜36℃で熱 not 原因）。ckptが無かったため**save_interval=100 steps(約3分)に短縮**し、`logs/tok_t{1,2}_v3.log` で3度目の再開。`--resume`付きなので次に落ちても直近ckptから復帰
  - **2026-12-02 20:52 再実行**: v3は step-00000300 まで進んで again シャットダウン。ckptが残っていたので `--resume` で**step-300から復帰成功**（`logs/tok_t{1,2}_v4.log` に `Resuming training from .../step-00000300` あり）
  - 途中確認: `grep 'val:' logs/tok_t{1,2}_v4.log | tail`、`nvidia-smi`
  - 完了後の判定: **完了（2026-12-03）** → `tokenizer/decision_8h.md`（**T2採用**・再計算後bpb 1.299 vs 1.466・Day 1レポート）

### Day 1（2026-12-03）: トークナイザ最終判定 **✅ T2採用**
- [x] T1/T2 8h判定ラン完了（各約6h・498M tokens・step-3800 ckpt）→ `analyze_tok_compare.py` で **T2 bpb=1.29909 < T1 bpb=1.46636**（2026-12-07再計算。旧6.55001/7.39341はbytes打ち切りによる絶対値エラーで判定は不変）→ **T2確定**（設計§3を完了）
- [x] 落とし穴#21: 集計スクリプトの①ログglob不一致（val loss=None）②bpb式の逆転（tokens/byteで割っていた）を修正。**修正前はT1が勝つ誤判定**だったので注意
- [x] 250W制限は再起動後も維持（`power.limit=250W` 実測）。Day 0の「再起動で解除」は本機では当てにならない
- [x] **効率化ベンチ実施**（同一2M tokens・2GPU・250W下）: baseline 141.93s → **micro8 131.98s（−7.0%）** / **compile reduce-overhead 132.20s（−6.9%）**。併用は134.84sで相乗なし。`max-autotune`はCUDA graph captureエラーで不採用。**電力減速8〜9%の約7%を回復**。本走は **micro8/global64 を推奨**（実効バッチ不変・VRAM 26GB）（Day 1レポート§3）
- [x] **DataTrove MinHash重複排除を実施**: 6.21GB/1.21M docs → 6.19GB/1,206,473 docs（重複6,760件除外・≈3.26B tokens）→ `data/main_txt_dedup/`。`run_main.py` の入力を差し替え済み。作業用に上げた`huggingface_hub`は1.3.7へ戻しlitgpt import確認済み（Day 1レポート§4）

## v1.0との会話方法

**一番簡単**: エクスプローラーで `<workspace>\chat_v1.0.bat` をダブルクリック（末尾で`pause`するのでウィンドウは閉じません）。

PowerShellから引数付きで：

```powershell
wsl.exe -- bash 'project/scripts/chat.sh' sft_main
```

- WSLシェル内なら `bash scripts/chat.sh sft_main`
- `ユーザー> ` で入力、`quit` / `exit` で終了。会話履歴を保持（2048トークン超で古い履歴を破棄）
- 直接LitGPT重み（`out/sft_main/`）を読むので**数値的に正確**。非対話の確認は `scripts/smoke_chat.py sft_main`
- **LM Studio標準ではまだ不可**（partial RoPE 16次元＋parallel residualを標準qwen3グラフが未対応）。GGUF自体は作成済みで、パッチ適用済みllama.cppでは動作確認済み（Day 5参照）

### Day 2: SFTパイロット（10k）
- [x] SFTデータをDL（`data/sft_raw/`）し整形（`data/sft_pilot/` train 9,495 / val 499・`data/sft_main/` train 125,749 / val 6,618）
- [x] `scripts/run_sft.py` で**アシスタント部分のみloss**のSFTを実装（1GPU・fp32+bf16 autocast・右パッドはcausal性格上安全）
- [x] 10k・1エポック完了（297 steps・24分・**val_loss 2.4479**）→ `out/sft_pilot/`。チャット形式は概ね学習したが内容は散列・事実誤り
- [x] **本番SFT完了（14:16 JST）**: magpie 132k・43.6M tokens・3930 steps・1h48m・**val_loss 2.0215**（パイロット2.4479→改善）→ `out/sft_main/`。途中ckpt39個削除・469GB空き
- [x] **v1.0を書き出し（14:29 JST・）**: SFTモデルを `ja350m_v1.0/model.safetensors`（721MB・SHA256 `0c18c23a…`）として作業フォルダ直下に保存。旧 `base_model_350m_safetensors/` は削除。partial RoPEの注意書きREADME同梱（素のHF/GGUFでは数値不一致）
  - **→ Day 5に `AhoLLM-350M-v1.0/`（カスタム実装・一致検証済み）へ置き換え済み。旧 `ja350m_v1.0/` は削除**
  - チャット確認: 形式は改善したが**内容はまだ弱い**（富士山を誤答、反復多め）。350M・43.6M tokensではこの程度。改善には2〜3エポック／品質フィルタ強化／1B化が必要
  - train loss≈8.1 vs val_loss=2.02の開きは要検証（valが短い回答に偏っている可能性）

### Day 2: 評価・動作確認・ファイル整理
- [x] **生成スモークテスト成功**: `scripts/smoke_generate.py` でfinal ckptをCUDA上で読み、日本語生成OK（約5秒/60トークン）。内容はBaseモデルらしく意味は弱い→SFT/CPTが必要
- [x] val曲線を集計 → `out/main_3b_t2/eval_summary.md`（22点・最終val 3.098・bpb 0.9888 ※再計算済み）
- [x] **ファイル整理**: `scripts/archive/` に使い捨て37本を移動（現役48本は直下）、`scripts/README.md` に索引作成、空フォルダ5個削除

### Day 5（2026-12-07）: 公開準備チェックリスト（計画書を取り込み）
- [x] 起動テスト再確認（`chat_v1.0.bat`→モデル読込・プロンプト・終了まで正常／1往復生成も正常）。※GPU電力制限250Wは再起動で解除され300Wに戻っている（再学習時は再適用を検討）
- [x] **① partial RoPE対応を実装・一致確認（Day 5・方式1）**: 名称は **AhoLLM-350M** に固定（仮称ja350mは廃止）。カスタム実装 `scripts/custom_model/`（`AhoLLMConfig`/`AhoLLMForCausalLM`・parallel residual・QK-norm・先頭16次元のみRoPE）を同梱し、LitGPT版と **logits最大差 3.5e-05・top1一致100%** を確認。配布フォルダは作業フォルダ直下 **`AhoLLM-350M-v1.0/`**（safetensors＋config＋実装＋`chat_template.jinja`＋`tokenizer.json`＋モデルカードREADME）。旧 `ja350m_v1.0/`・staging・中間exportは削除。**GGUF化も実施済み**（F16 722MB＋Q4_K_M 262MBを配布フォルダに同梱・メタデータ `rope.dimension_count=16`／冒頭文一致を確認。ただし実行にはパッチ適用済みllama.cppが必要で、**標準LM Studioでは現時点で読み込めない**。パッチは配布フォルダ内 `llama_cpp_ahollm.patch` 同梱）
- [x] **② 出所/ライセンス棚卸し（Day 5実施）**: fw2edu/fineweb-edu=**ODC-By**、ja_wiki=**CC BY-SA 3.0**（原本NII GitLab README）、code_stackはリポジトリ毎で採取範囲44,970docs集計（Apache-2.0 41%・MIT 28%等、GPL系copyleftなし）、magpie=**Apache-2.0**。帰属表示つき `NOTICE.md` を配布フォルダへ配置済み（Day 5レポート§2）
- [x] **モデルのライセンスを決定（Apache-2.0＋NOTICE帰属・）**: 配布フォルダに公式全文 `LICENSE` を配置し、モデルカードを `apache-2.0` に更新（Day 5レポート§2）
- [x] **③ 配布物**: `chat_template.jinja`・`LICENSE`（Apache-2.0全文）・`NOTICE.md`・モデルカード（`AhoLLM-350M-v1.0/README.md`、評価未実施項目と限界を明記・ライセンス確定済み）を配布フォルダに同梱。HFへのアップロードとDL検証も完了（Day 6）
- [ ] **④ GitHub/HF分離**: `.gitignore`（data/out/logs/重み）をリポジトリ化より先に用意。個人パス・GPU UUID/シリアルをスクラブ。重み721MBはGitHubに置かずHFへ
- [x] **⑤ HF非公開テスト（Day 6実施）**: 公式CLI v2.6.0を導入しログイン（user=oneko2222）。既存の非公開リポジトリへ全15ファイル（約1.7GB）をアップロード（commit `f1ff5301…`・private=true）し、後に **`oneko2222/AhoLLM-350M-v1.0` へリネーム済み**（コミット同一・非公開維持）。DLしてsafetensorsハッシュ一致＋生成同一を確認後、テスト用コピーは削除。その後レビュー修正（パラメータ数377,553,856・bpb再計算・scrub・model_id実値）を再アップロード（commit `886ba2ff…`）し、`hf repos settings oneko2222/AhoLLM-350M-v1.0 --public` で**公開済み**（private=falseを確認）
- 詳細は [`reports/2026-12-07_day5_report.md`](reports/2026-12-07_day5_report.md) と [`reports/2026-12-08_day6_report.md`](reports/2026-12-08_day6_report.md)

### Day 2: safetensors/GGUF化スモークテスト
- [x] `scripts/export_hf_safetensors.py` で final ckpt → **`out/export_hf/model.safetensors`（721MB・355テンソル・Qwen3互換config/tokenizer同梱）** を出力。さらに **`<workspace>\base_model_350m_safetensors\`**（作業フォルダ直下の新規フォルダ）へ一式コピー済み・SHA256一致・警告入りREADME同梱
- [ ] **HF/GGUFとしての数値一致は未達**: LitGPTはRoPEを先頭**16次元**だけに適用（`rope_n_elem=16`）するが、HF Qwen3は64次元全体を回転し `partial_rotary_factor=0.25` を無視 → logits差分 max 11.66。**変換にはカスタムmodelingコード（partial rotary対応）かGGUFの`n_rot=16`自前設定が必要**（Day 2レポート§1d）
  - 重み・埋め込み・q_normまでは一致を確認済み。`tie_word_embeddings=False`（FSDP保存でwte≠lm_head）も反映済み
  - 環境: transformers 5.25.1 / gguf / kernels導入。huggingface_hubは2.5.0を維持（1.3.7だとtorchmetrics経由でlitgpt importが壊れる。litgptは2.5.0で実測OK）

### Day 1〜3: 評価・引き継ぎ　〔GPU〕
- [ ] llm-jp-eval（base設定）
- [ ] val bpb 曲線検証、サンプル生成確認
- [ ] CPT引き継ぎリスト作成

---

## ディレクトリ構成

```
New AI用/
├─ project/            ← 本READMEのある作業ルート
│  ├─ configs/         モデル・学習設定（model_350m.yaml）
│  ├─ scripts/         env_check.sh / 01_download_data.sh など
│  ├─ data/
│  │  ├─ raw/          DL生データ（fw2edu / ja_wiki / en）
│  │  ├─ sampled/      トークナイザ学習用サンプリング
│  │  └─ tokenized/    bin/idx パッキング済み
│  ├─ tokenizer/       T1/T2 の .model/.txt と比較レポート
│  ├─ checkpoints/     学習ckpt（本走・プロキシ）
│  └─ logs/            実行ログ
├─ 350M_ja_llm_scratch_design.md
├─ 350M_ja_llm_dataset_examples.md
└─ llm_pretraining_tools_guide.html
```

## 運用ルール

- すべての生成物（データ・ckpt・ログ）は本ディレクトリ-tree内に置く。
- パスにスペースと日本語を含むため、シェルでは必ずクォート: `"project"`
- GPUを触るコマンドの前に必ず `scripts/env_check.sh` で占有状況を確認する。
