# 次世代麻雀 AI アーキテクチャ仕様書：`HakuSolver`（脱・単一 NN 丸投げ：数理 DP × Belief 推定 × CFR / 実時間 CRN 探索）

> [!IMPORTANT]
> **設計目標**: 「単一の Policy NN（2.24M）を on-policy PPO だけで鍛える」従来パラダイムの天井（和了率 `18.98%` vs Mortal `22.48%`、平均着順 `~2.70` 付近の壁）を構造的に突破し、**対 Mortal V4 平均着順 `< 2.45〜2.50`（明確な Mortal 超え）** を達成する。同時に、ハーネス分離によって **シミュレータロックインをゼロ** に保ち、本番配備環境（**VPS CPU `< 5.8 ms / 打`**）でそのまま動作する設計とする。

---

## 1. 背景：現行「単一 NN + PPO」の構造的ボトルネック

現行 `HakuZero-v7`（放銃率 `13.89%`、和了率 `18.98%`、対 Mortal `2.72025`）の挙動および理論限界は以下の 3 点に集約される。

| 課題領域 | 単一 NN + PPO で起きている現象 | 根本解決アプローチ |
| :--- | :--- | :--- |
| **① 離散組み合わせ算数と階段関数** | 4枚見えの壁（物理的0通り）、門前 vs 副露の2手先厳密受け入れ枚数差、オーラス100点差の着順逆転条件を連続表現で近似し、数%の数え間違い・副露判断ミスが発生 | **非 NN 化（C++17 厳密数理 DP レイヤ）**：未見牌から確定的に計算できる牌理・壁・条件戦を誤差 `0.0` で直出しする |
| **② 相手手牌推定と行動決定の混同** | 1回の Forward（`O(1)` 思考）で「相手3人の手牌事後分布のベイズ更新」と「先読み期待値積分」を同時に暗記させており、容量効率が悪い | **Belief（信念状態）の明示分離**：相手3人のテンパイ率・待ち・打点・牌割当尤度を **教師あり学習（ドリフトなし）** で専任推定する |
| **③ PPO の高分散・非均衡性** | 実際に選んだ 1 手しか更新しないため副露・押し引きの境界で分散が大きく、不完全情報ゲームのナッシュ均衡に収束しない | **CFR（反事実後悔最小化）＋ 共通乱数（CRN）分岐**：同一山・同一相手手牌上で候補手すべてを並列ロールアウトし、厳密な後悔値（Regret）で更新・探索する |

---

## 2. 全体アーキテクチャ（3 層ハイブリッド構成）

```mermaid
flowchart TD
    In["入力: MJAI イベント列 または obs_v7 (公開情報 + 自手14枚のみ)"] --> Tracker["軽量 PublicView / MjaiTracker (非公開情報アクセス 0)"]
    Tracker --> L1["Layer 1: 非NN C++17 厳密数理・牌理 DP (haku_exact_math.h, <0.05ms)"]
    Tracker --> L2Seq["Layer 2A: 軽量河時系列エンコーダ (GRU / 4-layer Transformer, ~0.7M)"]

    L2Seq --> L2Belief["Layer 2B: 教師あり Belief 推定ヘッド (テンパイ率・34種待ち確率・打点・粒子サンプリング尤度)"]
    L1 --> L2Tab["Layer 2C: 期待着順価値 & Prior 統合器 (GBDT Treelite または軽量 MLP)"]
    L2Belief --> L2Tab

    L2Tab --> Gate{"推論モード / 僅差判定 (Top1-Top2 EV差 < δ)"}
    Gate -->|"即決局面 (~75%): Tier-0"| ActFast["高速出力 (~1.0 ms CPU)"]
    Gate -->|"勝負所・副露・押し引き (~25%): Tier-1"| Sampler["C++ 条件付き手牌粒子サンプラ (M=32 決定化ワールド生成, ~0.15 ms)"]
    L2Belief --> Sampler
    Sampler --> L3Search["Layer 3: C++17 ビットボード CRN 分岐探索 (上位 K=4 候補手 × M=32 山 × H=12 手, ~1.8 ms CPU)"]
    L3Search --> ActSearch["CRN 期待着順最大化アクション出力 (合計 ~2.9 ms < 5.8 ms CPU)"]
```

---

## 3. 各レイヤの詳細技術仕様

### 3.1 Layer 1：非 NN・C++17 厳密数理レイヤ（`csrc/haku_exact_math.h`）

[haku_shanten_yaku.h](csrc/haku_shanten_yaku.h) の 18-bit パック済みシャンテン LUT（8.1 MB、アクティブ L2 `< 2.5 MB`）と役・符判定器をそのまま利用し、**公開情報＋自手牌のみ** から以下の厳密数理特徴量 `ExactMathFeat` を誤差ゼロで計算する。

1. **未見牌カウントと物理的待ち消去（壁・枯れ厳密フィルタ）**
   - 各牌種 $t \in [0..33]$ の未見枚数 $u(t) = 4 - \text{visible}(t) \in \{0,1,2,3,4\}$（赤5は物理未見フラグも保持）。
   - 他家が牌 $t$ でロン和了し得る未見組み合わせ数を厳密算出：
     - `ryanmen_combos[t]`（例：$t=3\text{s}$ に対し $u(4\text{s}) \times u(5\text{s})$ と $u(1\text{s}) \times u(2\text{s})$。$5\text{s}$ が 4 枚見えなら `45s` 両面組み合わせは **厳密に `0`**）
     - `kanchan_combos[t]`、`penchan_combos[t]`、`shanpon_combos[t]`（$u(t) \ge 2$ の場合のみ $\binom{u(t)}{2}$）、`tanki_avail[t]`（$u(t) \ge 1$）。
2. **門前 vs 副露の 1〜2 手先厳密牌理・期待打点 DP**
   - **自手番（打牌選択時）**: 各打牌候補 $d \in [0..36]$ について、未見牌総数 $U = \sum_t u(t)$ 上での
     - ① 現シャンテン数 $S(d)$、② 1手前進受け入れ枚数 $W_1(d) = \sum_{t \in \text{adv}(d)} u(t)$、③ 2手先テンパイ到達確率 $P_{\text{tenpai}, 2}(d)$、④ テンパイ時の期待有効待ち枚数および確定ドラ・役牌・タンヤオ・平和ベース期待打点 $E[\text{pts}|d]$。
   - **鳴き判断番（`CHI_L/M/R`, `PON`, `OPEN_KAN` vs `PASS`）**:
     - 「鳴いて打 $d^*$ した場合の最良 $(S, W_1, P_{\text{tenpai},2}, E[\text{pts}], \text{役確定フラグ})$」と「スルー（`PASS`）した場合の門前 $(S, W_1, P_{\text{tenpai},2}, E[\text{pts}])$」の **厳密差分 $\Delta$** を直接出力する。
     - ※ これにより「後付け・喰いタン・ドラ2以上の仕掛けでどれだけ速度と期待値が増減するか」を NN が推測する必要がなくなる。
3. **オーラス・南場条件戦の厳密必要打点テーブル**
   - 現在の点数ベクトル・局・本場・供託・親番から、各着順（1位浮上・2位浮上・ラス回避）を達成するために必要な **最小ツモ打点 / 直撃相手別最小ロン打点 / 流局聴牌可否フラグ** を 100 点単位で厳密算出する。

* **出力テンソル形状**: `tile_math: float32[34, 12]`、`action_glob_math: float32[32]`
* **計算コスト**: スーツ分解キャッシュ再利用により **CPU 1 コア `< 35 µs` / GPU 1 スレッド `< 2 µs`**。

---

### 3.2 Layer 2：教師あり Belief（相手手牌分布）推定器 ＆ GBDT / ハイブリッド価値器

行動選択をブラックボックス NN 1 本に任せず、**「事実との照合で 100% 教師あり学習できる予測タスク（Belief）」** と **「階段関数・閾値分岐に強い価値統合器」** に分離する。

#### Layer 2A + 2B：相手手牌 Belief 推定ネットワーク（教師あり学習＝ドリフト皆無）
* **入力**: `river_tok [96, 31]`（手出し・ツモ切り・リーチ・副露の時系列）＋ 公開グローバル特徴。
* **構造**: 軽量 4 層 Transformer / 双方向 GRU（`d_model=128`, 約 `0.65M` パラメータ、CPU 推論 `~0.8 ms`）。
* **予測ターゲット（すべて自己対戦・牌譜の真の手牌から厳密 Cross-Entropy / Brier 損失で学習）**:
  1. $p_{\text{tenpai}}^{(i)} \in [0, 1]$：他家 $i \in \{1,2,3\}$ の現在テンパイ確率
  2. $p_{\text{wait}}^{(i)}(t) \in [0, 1]^{34}$：他家 $i$ の各牌当たり確率（現物および `Layer 1` で全組み合わせ `0` の牌はハードマスク `0.0`）
  3. $\hat{c}_{\text{dealin}}^{(i)}(t) \in \mathbb{R}_+^{34}$：放銃時の条件付き期待失点
  4. $\psi_{i, t} \in \mathbb{R}^{34}$：**未見牌割当対数オッズ**（他家 $i$ の暗手牌に牌種 $t$ が含まれる相対尤度。Layer 3 の粒子サンプリングで使用）

#### Layer 2C：価値・方策統合レイヤ（GBDT `Treelite` または軽量 Residual Head）
* `Layer 1`（厳密牌理 DP・条件戦必要打点）＋ `Layer 2B`（放銃率 $\times$ 想定失点）が揃うと、各候補手 $a$ の短期期待収支はほぼ表形式（Tabular）の意思決定問題になる：
  $$\text{EV}_{\text{1-step}}(a) \approx P_{\text{win}}(a)\,E[\text{gain}|a] - \sum_{i=1}^{3} p_{\text{tenpai}}^{(i)}\,p_{\text{wait}}^{(i)}(\text{tile}(a))\,\hat{c}_{\text{dealin}}^{(i)}(\text{tile}(a))$$
* **ハイブリッド選択**:
  - **構成 α（NN 統一型）**: `Layer 1` の `tile_math [34, 12]` と `Layer 2B` の危険度マップを既存 [model_v7_torch.py](haku_engine/model_v7_torch.py) 系の軽量 Actor/Value Head に結合。`torch.compile` 一括学習が容易。
  - **構成 β（GBDT 決定木統合型・非 NN ソルバ）**: 抽出済みの各合法アクション特徴ベクトル（約 48 次元/候補手：厳密受け入れ枚数、打点、シャンテン差、3家別放銃期待失点、オーラス逆転条件達成フラグ、巡目）を **CatBoost / LightGBM（`Treelite` で C++ コンパイル、推論 `< 0.05 ms`）** に通して最終着順期待値 $\hat{Q}_{\text{rank}}(s, a)$ を出力。階段関数（点差閾値・残り枚数境界）に極めて強い。

---

### 3.3 Layer 3：CFR（反事実後悔最小化）学習 ＆ 本番 CPU 実時間 Belief-CRN 探索

#### A. インカーネル高速ロールアウト方策の副露対応アップグレード（必須前提）
現在の [haku_kernels.cu](csrc/haku_kernels.cu) 内 `haku_parallel_rollout_kernel` は「門前シャンテン前進＋役牌ポンのみ」の初期ヒューリスティックであるため、副露手の葉価値を過小評価しないよう以下の **Open-Call & Defense Fast Rollout Policy（C++ 約 40 行）** に拡張する：
1. **攻撃（副露解禁）**: 役牌確定・喰いタン確定（中張牌のみ＋鳴き後シャンテン前進）・またはドラ2以上保有時のシャンテン前進 `CHI / PON` を採用。
2. **守備**: リーチ者がいる場合、自身が2シャンテン以上なら現物・字牌を優先してベタオリする軽量ガードを追加。
3. **短手数ブートストラップ**: 終局まで転がすモード（`H = 200`）に加え、**`H = 8〜16` ステップ進めて `V_pub` / GBDT 価値器で葉評価を打ち切る Truncated CRN モード** をサポートする。

#### B. 学習時：GPU 並列 Counterfactual Regret Matching（Deep CFR / Gumbel-CRN）
PPO の「実際に打った 1 手だけの高分散勾配」を廃止（または補助化し）、`HakuEngine` の `1.6 KB TableState` クローン機能を使って **全有力候補手の同一山比較** を行う。

1. 意思決定局面 $s$ において、Prior 上位 $K$ 手（$K \in [4, 8]$、合法な `CHI / PON / RIICHI / PASS` は強制包含）を抽出。
2. `Layer 2B` の尤度 $\psi_{i,t}$ とフリテン・河制約を満たす決定化ワールド（相手手牌＋残り山）を $M = 16\sim 32$ 個サンプリング。
3. **共通乱数（Common Random Numbers）**: 同じワールド $\omega_m$ の山順序を $K$ 手すべてに共通適用して並列ロールアウト（`K × M = 128〜256` スレッド/局面、RTX 3080 Ti で `1,431万 steps/s`）し、各行動の着順価値 $\hat{Q}(s, a_k)$ を計測。
4. **反事実後悔（Counterfactual Regret）** を計算：
   $$r(s, a_k) = \hat{Q}(s, a_k) - \sum_{j=1}^{K} \pi(a_j | s)\,\hat{Q}(s, a_j)$$
5. Regret Network $R_\theta(s, a)$（Deep CFR）または Gumbel 方策改善ターゲット $\pi_{\text{imp}}(a_k|s)$ を更新し、静的アンカーへの微小 KL 正則化で搾取耐性を維持する。

#### C. 推論時（VPS CPU `< 5.8 ms` 予算内）：条件付き粒子フィルタ CRN 探索（Tier-1）
勝負所（上位候補手の期待着順差 `|\hat{Q}_1 - \hat{Q}_2| < \delta`、全打牌の約 25%）でのみ CPU 実時間探索を起動する。

| 処理ステージ | VPS CPU (2 vCPU / AVX2) 実測見込み時間 | メモリ使用量 |
| :--- | ---: | ---: |
| 1. MJAI イベント反映 ＋ `Layer 1` 厳密牌理 DP | `0.05 ms` | `< 16 KB` |
| 2. `Layer 2` 軽量 Belief + Prior / GBDT 推論 | `0.95 ms` | `< 8 MB` |
| 3. 重み付き未見牌シャッフル粒子生成（$M = 32$ ワールド、フリテン整合チェック付） | `0.15 ms` | `51.2 KB`（`32 × 1.6 KB` = L2 常駐） |
| 4. C++17 ビットボード CRN ロールアウト（$K=4 \times M=32 \times H=12 = 1,536$ steps） | `1.75 ms` | L1/L2 キャッシュ完結 |
| **合計レイテンシ（探索発動時）** | **`~2.90 ms`（予算 `5.8 ms` の半分）** | **追加 RAM `< 10 MB`** |

---

## 4. ハーネス設計：ロックインを防ぐ 3 段階デカップリング仕様

[eval_vs_mortal_libriichi.py](https://github.com/kusutohu1128/mahjong-ai-research/blob/main/colab_mahjax_v1/eval_vs_mortal_libriichi.py) の `PublicTracker` や本番 `riichilab_bot.py` を壊さず、かつ将来的な OSS 単体配布も可能にするため、**C++ コアを「学習用シミュレータ」と「公開情報のみの推論ハーネス」に明確に境界分離** する。

```mermaid
flowchart LR
    subgraph Stage1["段階①: 学習時のみ蒸留 (変更ゼロ)"]
        S1Train["HakuEngine + ExactMath + Deep CFR"] -->|"教師ターゲット蒸留"| Pkl[".to_jax_pkl() 既存互換モデル"]
        Pkl --> Eval1["eval_vs_mortal / riichilab_bot (無改造)"]
    end

    subgraph Stage2["段階②: Stateless 数理プラグイン"]
        ObsV7["任意の obs_v7 生成器 (Mahjax / libriichi)"] --> PureFn["haku_math_from_obs_v7(tile_34x63, glob_76)"]
        PureFn --> HybridModel["Belief NN + GBDT / Hybrid Head"]
    end

    subgraph Stage3["段階③: MJAI 標準プロトコル統合ハーネス"]
        MJAI["MJAI JSON イベント (天鳳 / 雀魂 / libriichi Arena)"] --> CppHarness["libhaku_agent.so (CUDA不要 純C++17: PublicTracker + ExactMath + CPU CRN探索)"]
        CppHarness --> OutMJAI["MJAI JSON アクション応答 (<3ms CPU)"]
    end
```

### 追加する公開 C ABI（CUDA 非依存・純 C++17 で単体ビルド可能）

```cpp
// 1. [段階②用] 既存の obs_v7 テンソルだけから厳密数理特徴量を生成する純粋関数（内部 TableState 不要）
void haku_cpu_exact_math_from_obs_v7(
    int batch_size,
    const float* tile_feat_34x63,   // in:  [B, 34, 63]
    const float* glob_feat_76,      // in:  [B, 76]
    float* out_tile_math_34x12,     // out: [B, 34, 12]
    float* out_glob_math_32         // out: [B, 32]
);

// 2. [段階③用] MJAI 公開イベントのみから非公開山マスク済み TableState (1.6KB) を構築するトラッカー
void haku_mjai_tracker_init(void* public_table_state, int seat_id, const RuleConfig* cfg);
int  haku_mjai_tracker_feed_json(void* public_table_state, const char* mjai_event_json, size_t len);

// 3. [段階③・推論探索用] Belief 対数オッズに基づく一貫した決定化ワールド生成 & CPU CRN アクション比較
void haku_cpu_sample_consistent_worlds(
    const void* public_table_state, // in:  公開情報のみ入った TableState (他家手牌・未見山は空)
    const float* opp_tile_log_odds, // in:  [3, 34] Layer 2B の割当対数オッズ
    int num_worlds,                 // in:  例 M = 32
    uint64_t rng_seed,
    void* out_determinized_states   // out: [M] 個の完全決定化 TableState (M * 1.6 KB)
);

void haku_cpu_crn_evaluate_candidates(
    int num_worlds,                 // in:  M = 32
    int num_candidates,             // in:  K <= 8
    const int32_t* candidate_acts,  // in:  [K] 比較したい合法 Action ID (0..86)
    int horizon_steps,              // in:  H = 12..200
    const RuleConfig* cfg,
    const void* determinized_states,// in:  [M] 共通乱数ワールド
    float* out_q_rank_ev            // out: [K] 各候補手の平均着順期待値 / スコア期待値
);
```

> [!TIP]
> **アンチチート（非公開情報リーク防止）の構造的保証**
> `haku_mjai_tracker_*` と `haku_cpu_exact_math_from_obs_v7` は未見山および他家暗手牌の配列を物理的に受け取らない（`0` 初期化固定）。これにより、[eval_vs_mortal_libriichi.py](https://github.com/kusutohu1128/mahjong-ai-research/blob/main/colab_mahjax_v1/eval_vs_mortal_libriichi.py) の Whitelist 規律と 100% 同じ情報境界が型レベルで保証される。

---

## 5. 品質検証ゲート（Verification Gates）

実装各フェーズにおいて、以下のテストをすべて通過することを次工程への必須ゲートとする。

1. **非公開情報ゼロリーク証明テスト（`test_zero_hidden_leak.py`）**
   - 任意の局面で「自分の手牌と公開河・副露・ドラ」を固定したまま、**残り山と他家3人の暗手牌だけを 1,000 通りランダムシャッフル** し、`ExactMathFeat` および `PublicTracker` 出力が **全ビット完全一致（`max|diff| == 0.0`）** することを検証。
2. **厳密牌理 DP vs 大数モンテカルロ一致テスト（`test_exact_math_dp.py`）**
   - ランダム 500 局面（門前・副露混在）において、DP が算出した 1 手・2 手先テンパイ到達確率と、実際に未見牌を $10^6$ 回一様抽選した経験確率の差が二項分布の標準誤差（$3\sigma$）以内に収まることを検証。
3. **副露ロールアウト無バイアステスト（`test_open_call_crn_unbiased.py`）**
   - 典型的な「喰いタン1シャンテン鳴き有利局面」「役牌バック鳴き有利局面」「面前平和リーチ有利局面」のベンチマーク局面集に対し、改良版ロールアウトカーネルの CRN 期待値が正しい優劣符号を返すことを検証。
4. **CPU レイテンシ保証ゲート（`bench_vps_cpu_budget.py`）**
   - `OMP_NUM_THREADS=1` および `2`（VPS 相当制約）にて、99 パーセンタイル応答時間が **`< 5.0 ms / decision`** に収まることを実測確認。

---

## 6. 段階的ロードマップ（現行 Phase 1B / Phase 2 からの接続）

現在別セッションで進行中の **Phase 1B（PyTorch 本番 PPO トレーナー）→ Phase 2（初期 GPU CRN）** の成果をベースラインとし、無理なく段階移行する。

| フェーズ | 実装スコープ | ハーネス形態 | 対 Mortal V4 目標着順 (Dev-1000 / 4,000半荘) |
| :--- | :--- | :--- | :--- |
| **現行 Phase 1B + 2** | PyTorch `train_ppo_v7.py` 高速ポリッシュ ＋ 初期 GPU CRN 蒸留 | 段階①（既存 `.pkl` 100% 互換） | `< 2.70` → `~2.63` |
| **v8-Alpha（数理 + Belief 分離）** | `csrc/haku_exact_math.h` 実装 ＋ 教師あり Belief 推定器（テンパイ率・待ち・割当尤度）学習 ＋ 副露対応ロールアウトカーネル | 段階②（`obs_v7` 数理プラグイン） | **`~2.55`**（和了率 `> 21.5%` 突破） |
| **v8-Beta（Deep CFR / GBDT 統合）** | PPO から GPU 並列 Counterfactual Regret Matching（Deep CFR）への学習則移行 ＋ GBDT (`Treelite`) / Hybrid 価値ヘッド検証 | 段階② または 段階③ | **`< 2.50`**（Mortal V4 と互角〜凌駕） |
| **v8-Release（実時間 Belief-CRN 探索）** | `libhaku_agent.so` MJAI 統合ハーネス ＋ 本番 CPU 3ms 粒子フィルタ CRN 探索（$M=32 \times K=4$）稼働 | 段階③（MJAI 標準 C++17 単体ランタイム） | **`< 2.45`（明確な Super-Mortal 領域）** |
