# MCHPRS fork — Redpiler 部品抽象化 (component abstraction)

> これは [MCHPR/MCHPRS](https://github.com/MCHPR/MCHPRS) の fork で、
> Redpiler に「部品の形ではなく振る舞いで同一視して LUT 等に置換する」
> 抽象化を追加する実験プロジェクトです。元の README は下にそのまま残してあります。
>
> This is a fork of MCHPRS experimenting with semantic component abstraction
> in Redpiler: replacing subcircuits by lookup tables / formulas based on
> their behavior, not their exact shape. The original README follows below.

## ダウンロード（実行ファイル）

ビルド済みバイナリは [Releases](https://github.com/nekoyukke/MCHPRS/releases)
の preview ビルドにあります。Windows は
`mchprs-x86_64-pc-windows-msvc.zip`（中身は `mchprs.exe`）を展開し、
適当なフォルダで実行してください。初回起動で `Config.toml` が生成され、
既定で `0.0.0.0:25565` で待ち受けます。Minecraft 1.21.8 クライアントで
`localhost:25565` に接続できます（オフラインログイン可）。
Linux / macOS 向けの tar.gz も同じ release にあります。

## なぜ

Redpiler の最適化は部品グラフの局所整理が中心で、形が少し変わると
畳み込みが死にます。例えば旧 AnalogRepeaters パスは完全形のアナログ
リピーター（リピーター15個・距離0〜14）しか畳めず、1個欠けたり
分岐タップがあると全部残りました（不正確として削除済み）。

この fork では、1入力の部品は信号強度16通りしかないことを使い、
振る舞いを16エントリ表にして置換します。一部欠け・分岐込みで畳めます。

## 実装済み

- **AnalogLut1**：1入力16エントリ・遅延1rtの LUT ノード。
  リピーター層を振る舞いで畳む抽象化パス（`analog-lut`、optimize 有効時）。
  短パルス延長・ノッチ吸収・過渡貢献まで仮想リピーター群で再現。
  出力強度は丸めず正確に保持。
- **AnalogLut2 / AnalogFormula**：2入力 LUT（256エントリ）と式フィット。
  `min(a+b,15)`、`max(a-b,0)`、min/max、bitwise 論理演算、比較など10種を
  256通り全一致で判定し、合えば式評価、合わなければ表。
  同一シンクへ入る LUT1 ペアの合併パス付き。
- **型分割（signal types）**：信号強度0〜15の分割として型を定義。
  例 `Bool := [0] | [1:15]`、`4NumSys := [0:3] | [4:7] | [8:11] | [12:15]`。
  `Any`（任意の値）と `Empty`（値が存在しない）を区別。
  設定ファイル読み込み、schematic Metadata への型定義埋め込み
  （設定ファイルで上書き可）、看板マーカー `in:<名前>:<型>` / `out:<名前>:<型>`。
- **自動コーン検出**：マーカーなしでも、レベル化コンパレータ部分グラフの
  境界を推定して畳みます。候補ノード（コンパレータ／サンプリングLUT）の
  連結成分ごとに境界入力・出力を求め、境界入力1〜2（アナログ）または
  証明可能な二値入力3〜6（Bool）、出力辺は出力ごとに1本、外部タップなし、
  レベル整合、初期状態整合、全列挙検証を通ったものだけ置換します。
  フィードバック環の一部、出力先がコンパレータ等の同一tick観測ノードの
  成分は保守的に棄却します（過渡順序は全列挙では証明できないため）。
  トーチは内部ノードとして許可されます（Normal優先度のサンプリング
  NOTとして列挙可能。側面リンクのあるトーチは棄却）。これにより
  アドレスデコーダー（トーチNOT＋コンパレータANDNOT列）やROMの
  ORプレーンが自動でTypedLutに畳まれます（4bitデコーダー密
  upstream-opt比0.24倍、4bit ROM 0.21倍）。ただし全経路の遅延が
  揃ったレベル化コーンだけです。段ごとにリテラルをバッファ塔で
  遅延整合させる形は畳まれますが、遅延のずれたチェーンは畳まれません。
  保守フェーズの後に大胆フェーズが走り、共有オペランド（fanoutノードを
  内部に含めて消費者を融合、多出力は既定32まで・サーバ設定）と、3〜4入力へのBool分割の
  推測（全アナログ列挙で検証され、間違っていれば畳まれないだけ）を試します。
  マーカーありコーンが優先で、自動検出は
  ポートに触れる成分を避けます。合成CPUベンチではマーカーなし大CPU密が
  upstream-opt比1.19倍→0.53倍になりました。
- **TypedLut（n入力LUT）**：入力ごとの型分割で表サイズが決まる汎用
  n入力LUT。アナログ16^n、Bool 2^n、4NumSys 4^nエントリ。マーカー型注釈
  からの分割は4入力まで全アナログ列挙でグループ不変性を検証し、
  5入力以上は証明可能な二値ソースのBoolのみ。既定上限は256エントリ・
  8入力で、サーバ設定で変更できます（後述）。多出力コーン（デコーダー/
  ROM等）は出力間で境界状態を共有し、入力変化1回で全体が1回だけ
  更新されます（出力ごとのtickエントリは同一tick順序保存のため維持）。
  これでデコーダー密の更新は57→5.4回/tickになりました。
- **緩和モード（`-r` / `--relaxed`、opt-in）**：アナログ層LUTの仮想
  リピーター通知を捨て、tick時サンプリングの表引きにします。保証は
  「入力を抽象化遅延より長く保持すれば、保持終了時の出力が正確モードと
  一致する」 settled-boundary 等価性のみです。同一tick内観測、サンプリング
  前に消える短パルス（正確モードは延長する）、tick途中の入力変化や
  過渡の到着tickのずれは保証されません。実測では疎な活動で速く
  （アナログ列50段 sparse 70 vs 144 ns/tick）、密・パルスでは遅いので、
  既定は正確モードのままです。
- **LUT定義の共有（インターン）**：同じ関数の部品が複数ある場合、
  AnalogLut1/2/TypedLut の不変部分（テーブル、ステージ定義、入力分割、
  サンプリング遅延）を内容で1個に共有し、各インスタンスは可変状態
  だけを持ちます。同一2入力LUT×100＋同一TypedLut×100の計測では
  定義ペイロードが47000B→470Bになりました。
- **LoopMemory**：delay-1 リピーター環／一様変換のコンパレータ環／
  奇数トーチの NOT 入り環（周期2倍）を検出し、タップを読み取りポート化。
  tick 世代から遅延評価し、ラン境界でのみ起床。外部書き込み入力は
  書き込みポートになり、共有テープへ次 tick 有効で書く。書き込みモードは
  Or（max併合）/ Set（15強制）/ Clear（0強制・遮断）/ Analog（正確な強度）/
  Subtract（減算、15で消去）で、競合は Clear > Set > Analog > Subtract > Or。
  コンパレータ環は変換 h の冪を表化して周回ごとの減衰等も遅延評価する。
  遷移が複数あっても、mismatch（出力が前任からずれている要素）が
  互いに隣接しなければ畳めます（隣接する交互パターン等は棄却）。
  タップ先がコンパレータでも環を検出します。
- **profitabilityゲート**：畳んでもイベントが減らず単価だけ上がる
  形（タップ多数の静かな環、浅く広い多出力コーン、小さいアナログ層等）は
  予測イベント削減が閾値（既定10%）未満なら畳みません。マーカーで
  明示した境界はゲートを迂回します。閾値はサーバ設定
  `redpiler_profit_min_saving_per_mille`（既定100、負値で無効化、
  900超は900に丸め）。これとループ起床削減で、合成大CPU疎は
  upstream-opt比約3.6倍負け→0.48倍、実CPU idleは負け→0.86倍に
  なりました。ただし活動パターン盲目なので、密な保持書き込みの
  中規模環（ring100密2.88倍負け）のような負けは残ります。
- **ループ起床コスト削減**：恒等変換環は実効テープを実体化し、
  ラン境界ビットセットで次起床を引く（63段スキャン廃止）。保持
  書き込みが無効（テープが既にその値）なら書き込み・読者走査を
  省略し、単独ライタならtick自体を止めます。タップ8本の環100
  密1602→27 ns/tick（ゲート棄却込み）、安定保持はほぼ無料です。
- **通知判定と評価の集約**：変化しない通知の評価skipに加え、
  boolクラス（トーチ/リピーター/ランプ/boolシンク）は入力
  カウントのbucket0のみ維持し、コンパレータは計算出力と
  現在出力のexact比較でskipし、トーチ/リピーター/
  コンパレータ/ランプの評価（スケジュール1件またはランプ
  即時点灯）は判定パス内で実行して再導出を廃止しました。
  実在CPU（Frostbyte 16-bit / BatPU-2）でtick約0.81〜0.82倍、
  コンパイルほぼ不変、出力一致を確認しています。評価を
  tick境界まで遅延させる集約は同一tick順序を壊すため
  採用していません。
- **加算器/CCA式畳み込み（マーカー前提）**：看板で
  `in:<group>_a<i>:Bool` / `in:<group>_b<i>:Bool` /
  `in:<group>_cin:Bool` / `out:<group>_sum<i>:Bool` /
  `out:<group>_cout:Bool` と指定すると、全列挙（既定上限131072通り、
  8bit分。サーバ設定 `redpiler_adder_max_combinations`）で
  sum=A+B+cin（減算の借り/キャリー両形式含む）を検証し、表なしの
  式評価ノードに置換します。入力ごとの到着遅延は履歴バッファで
  吸収し、物理リピーターは入れません。**保証はsettledのみ**：
  入力が最大遅延より長く安定すれば出力は正確ですが、CCA
  （キャリーキャンセルアダー）のデータ依存キャリー遅延やグリッチは
  再現されません（最悪遅延で配送）。8bit CCA密0.94倍・疎0.62倍、
  リップル8bit密0.71倍・疎1.28倍（疎は微負け）。幅は16bitまで。
- **JIT（実験的、既定無効）**：tickループ全体JIT。計測窓で hot な
  コンパレータ／トーチ／リピーター（ロック含む）／ランプ／
  ワイヤ／トラップドア／サンプリングLUT（AnalogLut1/2・
  TypedLut）の密なセグメントを Cranelift でネイティブ化し、
  コンパイル済みコードが tick キューを優先度・スケジュール順の
  まま駆動します（tick実行・下流通知・入力カウント維持・
  更新判定・スケジューリングまでネイティブ、セグメント外は
  ホストコールバック、境界通知は入口1回）。独立した
  サブ回路は1セグメントへ詰め合わせてよい（セグメントは
  ノード集合であり連結性は不要）。キューはホスト側で
  優先度別 dirty リストへ安定分割して1回走査し、スケジューラ
  スロットは常駐配列＋dirtyマスクで同期します。サンプリング
  LUT の可変状態は設置時に種付けしたシャドウ状態で保持し、
  段付き（staged）LUT と LoopMemory は対象外です。
  非同期コンパイル＋予算＋構造ハッシュキャッシュ、失敗時は
  インタプリタ。セグメントは内部辺密度・tick率・全セグメント
  合算の tick イベント占有率・絶対 tick イベント数のゲートを
  通ったものだけコンパイルします（通知ばかりで tick しない
  マッチ網や占有率の低いセグメントは境界単価に負けるため）。
  実測（release、中央値、2026-12-15）では、密コーンワイド
  抽象化 10330→9303 ns/tick（JIT 200ノード、約10%）、
  抽象化なしコーンチェーン100 3865→3395（103ノード、約12%）、
  合成大CPU抽象化なし 34628→34369（768ノード、約1%）と
  効く回路が出ましたが、実CPU・合成大CPU抽象化・アナログ列・
  同一LUT群ではゲート不発火（0ノード）で、劇的な高速化では
  ありません。コンパイルは約15〜19msで、回収には密な活動の
  継続が要ります。既定無効のままです。
  サーバ設定 `redpiler_jit_enabled`（既定 false）、
  `redpiler_jit_window_ticks`（2000）、
  `redpiler_jit_hot_rate_per_1000`（500）、
  `redpiler_jit_max_nodes`（2048）、
  `redpiler_jit_segment_size`（256）、
  `redpiler_jit_max_segments`（8）、
  `redpiler_jit_density_per_mille`（500）、
  `redpiler_jit_min_segment_nodes`（16）、
  `redpiler_jit_tick_rate_per_1000`（400）、
  `redpiler_jit_coverage_per_mille`（600）、
  `redpiler_jit_min_tick_events_per_1000`（64000）、
  `redpiler_jit_compile_budget_ms`（2000）で調整できます
  （不正値は丸め、プレイヤーフラグなし）。
- 自由運転ループ: publishは変更セクションだけを送り、tick lagは
  `free_run_max_lag_ms`（既定100、0で旧挙動）まで保持して
  batchが育つようにしています。batch目標時間は
  `free_run_batch_ms`（既定0=world send interval、上限50ms）で
  調整できます（どちらも不正値は丸め）。実サーバ自由運転では
  実在CPUで `/rtps 400000` 上限に到達します。

## 制限・残課題

- tick 優先順位は depower(Higher)/power(High) を分け、閾値通知
  バッチごとにスケジューラエントリを持つので、同一優先順位の競合が
  途中出力をサンプルする順序も保存される。サンプリングLUTと
  ループ読み取り起床の同一tick順序は近似。
  畳んだブロック状態は復元されない（既存 optimize の警告範囲内）。
- 等価性の基準は Redpiler の意味論（バニラではない）。
- マーカー区切り／自動検出のコンパレータ・コーンは全列挙して式/表
  LUT 化できる（リピーター/トーチ入りコーン、内部多枝が同一出力へ
  合流するコーンは対象外）。自動検出はフィードバック環の一部と、
  出力先が同一tick観測ノード（コンパレータ/トーチ/サンプリングLUT）の
  成分を棄却する。RIL dump はポート注釈・型定義・typed_lut も往復する。
- n入力LUTの上限（既定256エントリ・6入力）を超えるコーンは畳まれない。
  上限を上げれば大きいコーンも畳めるが、全列挙コンパイルコストと
  表のキャッシュ圧が増える。アナログ3入力（4096エントリ）は既定では
  対象外で、分解かBDD/範囲圧縮が筋。
- ループメモリ：偶数トーチの環と外部書き込みのある反転環は畳まない。
  コンパレータ環は一様変換のみで、隣接 mismatch（ラン長1）がある
  初期パターンは畳まない。Analog 正確書き込みはモードとして
  提供するが回路形からの検出は未対応。タップ先が同一tick観測
  ノードの場合、サンプルが1tickずれることがある（環パターン自体の
  tick 境界値は一致する）。
- n層はステージ・パイプラインとして1ノードに合成できる（`delay: n`、
  表は f_n∘…∘f_1）。depower/power は別優先順位エントリで発火する。

## 使い方

### 有効化

抽象化パスは optimize 有効時のみ走ります（マーカー看板の読み取り自体は
常時行われますが、置換はしません）。

```text
/redpiler compile -o        （短縮形: /rp c -o）
/redpiler reset             （短縮形: /rp r）
```

`-o` は `--optimize` と同じです。`-r` / `--relaxed` は緩和モード
（settled-boundary 等価性のみ、短パルスは延長されません）。他のフラグ
（`-i` io-only、`-u` update、`-d`/`-c` wire-dot/cross-out、
`-l` illegal-states-out）は既存 Redpiler と同じ意味です。optimize は既存の警告通りビルド状態を壊しうるので、
バックアップを取ってから使ってください。畳まれたブロックの見た目や
状態は実行中・reset 時に復元されません。

### 看板マーカー（ポート指定）

コーン抽象化はマーカーで区切られた部品だけを対象にします。看板の
どれか1行に次の形式で書きます（型は省略可、省略時は `Analog`）。

```text
in:<名前>:<型>     例: in:a:Analog
out:<名前>:<型>    例: out:y:Bool
```

- 名前は英数字と `_`、64文字まで。同じ名前のマーカーが2つあると
  2つ目以降は警告してスキップされます（in/out で同名も不可）。
- 看板は対象ノードの上下左右前後（6近傍）のどこかに置きます。
  壁看板でも立て看板でも、看板ブロック自体が隣接していれば判定は
  同じです。ただし看板が配線の場所を塞がない位置（部品の横や上）に
  置くのが実用的です。
- 隣接ノードが1つだけならそれがポートになります。複数ある場合は
  ダイオード（リピーター/コンパレータ）がちょうど1つだけの時に
  それを選びます。それ以外（ダイオードが0個か2個以上）は曖昧として
  スキップされます。看板の周りに余計な部品を置かないのが確実です。
- 未知の型名のマーカーもスキップされます。
- 入力ポートは部品の入力端子（通常は入力を受けるコンパレータ）、
  出力ポートは出力先（ランプ等）に付けます。入力はアナログ1〜2個、
  型注釈付きなら3〜8個（表エントリ上限内）。マーカーなしでも
  自動コーン検出が働きますが、境界を明示したい場合や4NumSys等の
  分割を使いたい場合はマーカーが必要です。
- 加算器は名前規約で指定します：`in:alu_a0:Bool`〜`in:alu_a7:Bool`、
  `in:alu_b0:Bool`〜、`in:alu_cin:Bool`、`out:alu_sum0:Bool`〜、
  `out:alu_cout:Bool`（group名は任意、ビットは0から連続）。
  全列挙で式が確認できた場合だけ畳まれ、保証はsettledのみです。

### 型定義

型は信号強度0〜15の分割です。同じグループ内の強度は等価として
扱われます。出力強度が代表値に丸められることはありません。

```text
Bool    := [0] | [1:15]
Analog  := [0] | [1] | [2] | ... | [15]
4NumSys := [0:3] | [4:7] | [8:11] | [12:15]
Maybe   := Empty | [0] | [1:15]
```

- `Bool` と `Analog` は組み込みです。
- グループは0〜15を重なりなく全部覆う必要があります。`Empty`
  （信号が存在しない/未接続）は単独グループとして書けます。
  ただし実行時には Empty と強度0は区別されないため、Empty を
  区別する型のポートは「検証済み」にはなりません（分類としてのみ有効）。
- 入力型は前提条件です。その型のグループ内で部品の振る舞いが
  変わる場合、その前提は記録されますが表自体は正確なままです。
  出力型は全列挙で検証されます。

型定義の置き場所は2つあり、後が優先します。

1. schematic 埋め込み（`RedpilerTypes` メタデータ）
2. サーバ設定ファイル（上書き）

設定ファイルはサーバ設定 `redpiler_types_file`（既定
`redpiler_types.txt`、サーバ起動ディレクトリからの相対パス）で
指定します。1行1定義、`#` コメント可、64KiBまで。ファイルが
無ければ無視されます。壊れた定義は全体が無視されます（原子的）。

### LUT上限の設定（サーバ設定）

`Config.toml` で n入力LUT と自動コーン検出の上限を制限できます。
プレイヤーの compile フラグからは変更できません（巨大な上限で
コンパイル時に巨大表を列挙させるのを防ぐため）。不正値（0や巨大値）は
安全な範囲に丸められます。等価性はどの値でも保たれ、畳まれる範囲だけが
変わります。

```toml
redpiler_lut_max_entries = 256      # 表エントリ上限（16〜4096に丸め）
redpiler_lut_max_inputs = 8         # 型付きLUTの最大入力数（2〜8）
redpiler_auto_cone_min_nodes = 4    # 自動検出の最小内部ノード数
redpiler_auto_cone_max_nodes = 1024 # 自動検出の最大内部ノード数
redpiler_auto_cone_max_outputs = 32 # 自動検出の最大出力数（1〜64）
redpiler_profit_min_saving_per_mille = 100 # 予測削減の下限‰（負値でゲート無効、900超は900）
redpiler_abstract_budget_ms = 1000   # 抽象化探索の予算ms（安全網、10〜60000に丸め）
redpiler_adder_max_combinations = 131072   # 加算器全列挙上限（16〜1048576）
```

既定256エントリは実測のスイートスポットです（アナログ2入力=256、
Bool 6入力=64、4値4入力=256）。これ以上は全列挙コンパイルコスト
（エントリ数×内部サイズ、型付きは不変性検証で16^入力数）と表の
キャッシュ圧が増える割に、実回路は小さいコーンへ分解できることが
多く収穫逓減です。

### hot/cold 計測（どこが熱くてどこが冷たいか）

回路全体を動かして、ノード/部品ごとの活動量（tick回数、更新受信、
出力変化、スケジューラ投入）を数え、hotな部分とcoldな部分を出す
仕組みです。抽象化が効くのはhotな部分だけなので、「畳んでも速く
ならない」時はまずここを見てください。coldが多い回路は、畳むより
緩和モードや配置の見直しが効くことがあります。

有効化はサーバ設定のみです（プレイヤーフラグでは変更できません）。
既定は無効です。有効にすると活動量配列への加算がイベントごとに
走るため、巨大回路の通常運転では切っておくのがおすすめです
（実測のoverheadは誤差〜数%でした）。

```toml
redpiler_profiling_enabled = false          # 有効化（要再コンパイル）
redpiler_profiling_hot_rate_per_1000 = 500  # hot閾値: 1000tickあたりイベント数（500=0.5/tick）
redpiler_profiling_cold_rate_per_1000 = 10  # cold閾値（10=0.01/tick、hot以下に丸め）
redpiler_profiling_hot_count = 0            # hot絶対閾値（総イベント数、0=無効。率とOR）
redpiler_profiling_cold_count = 0           # cold絶対閾値（0=無効。率とAND）
redpiler_profiling_top_n = 20               # ランキング行数（1〜200に丸め）
redpiler_profiling_window_ticks = 0         # 集計窓tick数（0=コンパイル以降ずっと）
```

使い方は、設定を有効にして再コンパイルし、回路をしばらく動かして
から `/rp hot`（別名 `/rp profile`）を実行します。hot/cold/neither
の数、hotな部品トップN（種別・座標・イベント内訳）、16x16ブロック
列ごとのhot領域ランキング、coldの種別内訳が出ます。

フローグラフ（`backend_graph.dot`、API/rilc経由の `--export-dot`）
にも活動量が注記され、hotは赤太枠、coldは水色で色付けされます。

コンパイル時には、ノード種別ごとの数とストレージ別の推定バイト数
（ワーキングセット）が trace ログに出ます。グラフがCPUキャッシュに
収まるかの目安にしてください。

### schematic と WorldEdit

- `//copy` / `//cut` すると、プロットに付いている型定義が
  クリップボードに引き継がれます。`//save <名前>.schem` で
  schematic のメタデータに埋め込まれ、`//load` → `//paste` で
  貼り付け先プロットへマージされます（後から貼った定義が優先、
  合計64KiBまで）。看板マーカー自体は通常の看板として残るので、
  メタデータを消す他ツールを通してもマーカーは生き残ります
  （型定義は消えるので、その場合は設定ファイル側に置いてください）。
- 回転・反転（`//rotate` / `//flip`）でも型定義は保持されます。
  看板の隣接関係も一緒に回るので、マーカーはそのまま効きます。

### 実例：最小の a+b コーン

コンパレータだけで `min(a+b, 15)` を作る形です。定数15は満タンの
容器（樽など）をコンパレータで読む等で作ります。

```text
                 定数15        定数15
                   │             │
  in:a ──側面→ [減算 L1] ──→ [減算 L2] ──側面→ [減算 L3] ──→ out:y
                   15-a          │              15-(15-a-b)
  in:b ──→ [比較 id] ──側面─────┘
              b（1段遅延）
```

- L1: 後面=定数15、側面=a → `15-a`
- id: b を比較モードで通すだけ（遅延合わせ）
- L2: 後面=L1、側面=id → `15-a-b`（0で飽和）
- L3: 後面=定数15、側面=L2 → `min(a+b, 15)`
- 看板は a の入力コンパレータの横に `in:a:Analog`、b の横に
  `in:b:Analog`、出力ランプの横に `out:y:Analog`。
- 全経路の遅延が3段で揃っている（レベル化）ことが条件です。
  b の遅延合わせを省くと畳まれません。

### 抽象化が効く条件・効かない条件

- **アナログリピーター層**（マーカー不要）：1つの信号源から
  delay 1rt のリピーター層を通ってシンクへ入る形。一部欠け・
  分岐タップ可。ロック入力のあるリピーター、delay 2以上、
  facing-diode、初期状態が矛盾する層はその部分だけ残ります。
- **コーン**（マーカー任意）：入力1〜2（アナログ）または型注釈／
  二値証明付き3〜8・出力1つ以上のレベル化コンパレータ/トーチ・コーン
  （定数入力可）。内部にリピーター、外部へのタップ、サイクル、
  遅延の不整合、内部多枝が同一出力へ合流する形は対象外です。
  デコーダー/ROMはこの形で自動検出されます（レベル化必須）。
  自動検出ではフィードバック環の一部と、出力先がコンパレータ等の
  同一tick観測ノードの成分も対象外です。
- **ループ環**（マーカー不要）：delay 1rt のリピーター環、
  一様変換のコンパレータ環、奇数トーチの NOT 入り環。
  外部入力は書き込みポートになります（リピーターへの入力=Set 15、
  コンパレータ後面=Or、減算側面=Subtract で15なら遮断）。
  偶数トーチの環、外部書き込みのある反転環は畳まれません。
- 性能は条件次第です。密に活動する大きい回路では速くなりますが、
  疎な回路や小さい回路では固定コストで負けることがあります。
  自動コーン検出によりマーカーなしでも密な合成CPUで速くなりました
  （大CPU密 upstream-opt比0.53倍）が、疎な活動ではループ読み取り
  起床の固定コストで依然負けます。緩和モード（`-r`）は疎で勝ち
  密・パルスで負けるので、活動パターンに合わせて選んでください。

### 疎な活動と密な活動（性能の読み方）

Redpiler はイベント駆動なので、速さは回路の大きさよりも
「毎tickどれだけ変化するか」で決まります。活動パターンは4つに分けられます。

- **密（dense）**：クロック駆動で毎tick多くが変化する回路。
  動いているCPUのALU/制御、常時回るカウンタ、毎tick値が変わるバス。
- **疎（sparse）**：たまにしか変化せずアイドルが多い回路。
  フェッチ時だけ動く部分、イベント駆動の入力処理、止まっているCPU。
- **パルス（pulse）**：短いパルスが飛ぶ回路。書き込みパルスで
  ループメモリを叩く形、単発のトリガ。
- **安定保持（stable）**：入力が長く一定に保たれる回路。
  保持されたレジスタ値、定数バス。

抽象化が勝つ/負ける場所（release実測、upstream-opt比）:

| 対象 | 密 | 疎 | パルス |
|---|---:|---:|---:|
| コーン100段 | 0.07倍（圧勝） | 1.33倍（微負け） | 0.21倍 |
| アナログ列50段 | 0.90倍 | 0.55倍 | 0.77倍 |
| アナログ列（一部欠け） | 1.24倍（負け） | 0.76倍 | - |
| ループ環1000 | 3.3倍（保持書き込み） | 0.51倍 | 0.02倍（圧勝） |
| 合成CPU大（自動検出） | 0.53倍 | 約3.6倍（負け） | 0.64倍 |

- **密なコーンは圧勝**します。100段コーンが1ノードの表引きになるためです。
- **アナログ層は互角〜勝ち**。仮想リピーターの通知処理が実物15個と
  同程度のコストなので、波面が密だとノード数削減が効きません。
  一部欠け層の密では負けます。
- **疎なコーンは微負け**。サンプリング起床の固定コストが、
  そもそも仕事が少ないイベント駆動に対して目立ちます。
- **ループメモリは保持書き込みと疎で負け、パルス書き込みで圧勝**。
  素の環は境界でしかtickしないため元々ほぼ無料で、読み取り起床の
  固定コストが相対的に大きく見えます（絶対値は最大でも約1.7µs/tick）。
  疎な合成CPUの負けも主因はこれです。

自分の回路の判断目安:

- クロックが毎tickロジックの大半を切り替えているか → 密。抽象化向き。
- ALU/コーンが連続動作か、フェッチ時だけか → 後者なら疎寄り。
- レジスタ環への書き込みは保持かパルスか → パルスなら圧勝、保持なら微負け。
- アナログバスは値が変わり続けるか、ほぼ定数か → 定数なら疎。
- 下流が同一tickの過渡を見るか、クロック境界の確定値だけか →
  後者なら緩和モード（`-r`）も候補。緩和モードは疎・安定保持で勝ち
  （アナログ列50段 sparse 70 vs 144 ns/tick）、密・パルスでは遅く
  短パルスも延長されないので、密な回路には使わないでください。

コンパイル時間は抽象化で常に重くなります（全列挙のため）。
密に動く回路では数百tickで回収できますが、疎な回路では回収できない
ことがあります。

### 実機E2E検証と手動確認手順

プロトコルbot（Minecraft 1.21.8 / protocol 772、オフラインログイン）で
実サーバに接続し、schematicを `//load` + `//paste` し、
`/rp compile` と `/rp compile -o` の両方でレバーを切り替えて
ランプのブロック更新を観測するE2Eを自動化しています
（`e2e_bot.py`、identityコンパレータ列とa-b減算コーンの2回路）。
抽象化あり/なしでランプ状態列が一致することを確認済みです。
botは描画・物理・インベントリUIを持たないので、それらは未検証です。

手動確認（Minecraft 1.21.8クライアント）:

1. `cargo build -p mchprs` してサーバを起動（既定ポート25565）。
2. クライアントで `localhost:25565` に接続（オフラインログイン可）。
3. 回路を置く（またはschematicを `schems/` に置いて `//load <名前>` → `//paste`）。
4. `/rp compile -o` を実行し、レバーを切り替えてランプを確認。
5. `/rp reset` → `/rp compile` でも同じランプ挙動になることを確認。
6. 終わったら `/rp reset`。

tick世代カウンタはu64です（通常レートで約13.6年で周回するu32でも
実害はほぼありませんが、`/radv` で一気に進めると到達可能だったため。
u64化のコストはスケジューラ/記帳エントリの世代フィールドが
4→8バイトになるだけで、ノード本体のレイアウトは変わりません）。


### Minecraft で実際に作れる形か

発火条件は実配置で成立する形だけを対象にしています。

- アナログ層は通常のアナログリピーター配線そのものです
  （欠けた・分岐した形も実在します）。
- コーンはコンパレータの後面/側面入力と定数（容器読み）だけで
  構成され、上の a+b 例のように実配置できます。ただし
  「全経路の遅延が揃っている」レベル化は設計側の制約で、
  自然に作った回路が偶然満たすとは限りません。
- 環はリピーター/コンパレータ/トーチのループ配線で、タップは
  環要素に隣接するコンパレータ、書き込みは環要素への外部入力
  （レバー/ダスト）として実在します。遮断は減算側面に15を入れる形、
  入力はリピーター後面へ15を入れる形に対応します。
- 看板は対象ブロックに隣接させればよく、配線を塞がない横・上に
  置けます。ただし隣に別のダイオードがあると曖昧でスキップされる
  ため、密集した回路では看板の置き場所に工夫が要ります。
- テストの合成回路には、グラフ上は可能でも幾何学的に同時には
  置けない接続（1つの信号源から多数の側面入力へ等距離で配線する等）
  が含まれます。等価性検証としては有効ですが、性能数字は
  実回路の構成比で変わります。

### トラブルシュート（畳まれない時）

1. `-o` を付けたか。付けないと抽象化は走りません。
2. 看板の隣にダイオードが2つ以上ないか。看板をずらして
   対象だけに隣接させてください。
3. 型名が定義されているか。組み込みは `Bool` / `Analog` のみで、
   それ以外は設定ファイルか schematic 埋め込みが必要です。
4. マーカー名が重複していないか（in/out 同名も不可）。
5. コーンの遅延が全経路で揃っているか。短い経路には比較モードの
   コンパレータを挟んで遅延を合わせてください。
6. コーン内部から外へタップが出ていないか、内部に
   リピーターが混ざっていないか。加算器は名前規約
   （`<group>_a<i>`等）とビット連続性を確認してください。
7. 初期状態が定常でない（信号が伝播中）と畳まれません。
   入力を安定させてからコンパイルしてください。
8. 環の場合、外部書き込みのある反転（NOT入り）環や偶数トーチ環は
   仕様として畳まれません。

## テスト

```shell
cargo test -p mchprs_redpiler -p mchprs_schematic
cargo run -p rilc -- test crates/redpiler/ril_tests
```

---

# Minecraft High-Performance Redstone Server

[![Build Status](https://github.com/MCHPR/MCHPRS/actions/workflows/build.yml/badge.svg)](https://github.com/MCHPR/MCHPRS/actions/workflows/build.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Discord Banner 2](https://discordapp.com/api/guilds/724072903083163679/widget.png)](https://discord.com/invite/svK9JU7)

A Minecraft 1.20.4 creative server built for redstone. Each 512x512 plot runs on a separate thread, allowing for less lag, more concurrency, and many awesome extra features!

MCHPRS is very different from traditional servers. Because this server is tailored to the use of computational redstone, many things that are a part of Vanilla Minecraft servers don't exist here. That being said, MCHPRS comes with many of its own unique features.

MCHPRS has made it possible to run programs such as [a limited form of Minecraft](https://www.youtube.com/watch?v=-BP7DhHTU-I) on CPUs in Minecraft. To accomplish these speeds, we created [Redpiler](docs/Redpiler.md), the "Redstone Compiler".

## Table of Contents

- [Table of Contents](#table-of-contents)
- [Building](#building)
    - [Features](#features)
- [Configuration](#configuration)
    - [LuckPerms](#luckperms)
- [Usage](#usage)
    - [General Commands](#general-commands)
    - [Plot Ownership](#plot-ownership)
    - [Worldedit](#worldedit)
    - [Redpiler](#redpiler)
- [Acknowledgments](#acknowledgments)
- [Contributing](#contributing)
- [License](#license)

## Building

If the Rust compiler is not already installed, you can find out how [on their official website](https://www.rust-lang.org/tools/install).

```shell
git clone https://github.com/MCHPR/MCHPRS.git
cd MCHPRS
cargo build --release
```

Once complete, the optimized executable will be located at `./target/release/mchprs` or `./target/release/mchprs.exe` depending on your operating system.

`cargo run --release -p mchprs_world_exporter -- world <saves>` writes the plots of `world` as a new Minecraft save in the directory `<saves>`.

### Features

| Feature | Default | Adds |
| --- | --- | --- |
| `luckperms` | Yes | [LuckPerms](#luckperms) permissions |

Enable a feature with `--features <name>`, or leave out the default ones with `--no-default-features`.

## Configuration

MCHPRS will generate a `Config.toml` file in the current working directory when starting the server if it does not exist.

The following options are available at the toplevel (under no header):
| Field | Description | Default |
| --- | --- |--- |
| `bind_address` | Bind address and port | `0.0.0.0:25565` |
| `motd` | Message of the day | `"Minecraft High Performance Redstone Server"` |
| `chat_format` | How to format chat message interpolating `username` and `message` with curly braces | `<{username}> {message}` |
| `max_players` | Maximum number of simultaneous players | `99999` |
| `view_distance` | Maximal distance (in chunks) between players and loaded chunks | `8` |
| `whitelist` | Whether or not the whitelist (in `whitelist.json`) should be enabled | `false` |
| `schemati` | Mimic the verification and directory layout used by the Open Redstone Engineers [Schemati plugin](https://github.com/OpenRedstoneEngineers/Schemati) | `false` |
| `block_in_hitbox` | Allow placing blocks inside of players (hitbox logic is simplified) | `true` |
| `auto_redpiler` | Use redpiler automatically | `false` |
| `autosave_interval_seconds` | Time between plot autosaves (in seconds) | `0` (disabled) |

To change the plot size edit the constants defined in [plot/mod.rs](./crates/core/src/plot/mod.rs).

### Velocity

MCHPRS has no support for player authentication on its own, but supports Velocity modern ip-forwarding.

To use [Velocity](https://papermc.io/software/velocity) ip-forwarding, you must have a Velocity proxy set up and configured. Make sure `player-info-forwarding-mode` is set to `modern` in your Velocity config. Then, append this to your `Config.toml`:

```toml
[velocity]
enabled = true
# This is the secret contained within `forwarding-secret-file` from your velocity config,
# NOT the path to the file.
secret = "<secret>"
```

### LuckPerms

MCHPRS has basic support for LuckPerms with MySQL or MariaDB remote database storage. This implementation has no commands or interface and would have to be managed through LuckPerms running on a proxy (`/lpb`) or other server (`/lp`)

Requires the [`luckperms` feature](#features).

To use LuckPerms, append this to your `Config.toml`:

```toml
[luckperms]
# Define the address for the database.
host = "localhost"
# The name of the database the LuckPerms data is in.
db_name = "minecraft"
# Credentials for the database.
username = "minecraft"
password = "minecraft"
# The name of the server, used for server specific permissions.
# See: https://luckperms.net/wiki/Context
server_context = "global"
```

## Usage

### General Commands
| Command                     | Alias           | Description                                                                                                                                                           |
|-----------------------------|-----------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `/rtps [rtps\|unlimited]`   | None            | Set redstone ticks/s (fractional or `unlimited`). Default: 10. There are two game ticks per redstone tick.                                                            |
| `/radvance <ticks>`         | `/radv`         | Advances the plot by `<ticks>` redstone ticks.                                                                                                                        |
| `/teleport <player>`        | `/tp`           | Teleports you to `<player>`.                                                                                                                                          |
| `/teleport <x> <y> <z>`     | `/tp`           | Teleports you to `<x> <y> <z>`. Supports relative coordinates. Floats can be expressed as described [here](https://doc.rust-lang.org/std/primitive.f64.html#grammar). |
| `/speed <speed>`            | None            | Sets your flyspeed.                                                                                                                                                   |
| `/gamemode <mode>`          | `/gmc`, `/gmsp` | Sets your gamemode.                                                                                                                                                   |
| `/container <type> <power>` | None            | Gives you a container (e.g. barrel) which outputs a specified amount of power when used with a comparator.                                                            |
| `/worldsendrate [hertz]`    | `/wsr`          | World updates/s (0-1000, fractional; 0 disables periodic sends). Default: 60.                                                                                         |
| `/toggleautorp`             | None            | Toggles automatic redpiler compilation.                                                                                                                               |
| `/stop`                     | None            | Stops the server.                                                                                                                                                     |

### Plot Ownership
The plot ownership system in MCHPRS is very incomplete.
These are the commands that are currently implemented:
| Command | Alias | Description |
| --- | --- |--- |
| `/plot info` | `/p i` | Gets the owner of the plot you are in. |
| `/plot claim` | `/p c` | Claims the plot you are in if it is not already claimed. |
| `/plot auto` | `/p a` | Automatically finds an unclaimed plot and claims. |
| `/plot middle` | None | Teleports you to the center of the plot you are in. |
| `/plot visit <player> [index]` | `/p v` | Teleports you to a player's plot. |
| `/plot tp <x> <z>` | None | Teleports you to the plot at `<x> <z>`. Supports relative coordinates. |
| `/plot lock` | None | Locks the player into the plot so moving outside of the plot bounds does not transfer you to other plots. |
| `/plot unlock` | None | Reverses the locking done by `/plot lock`. |
| `/plot select` | `/p sel` | Uses WorldEdit to select the entire plot. |

### Worldedit
MCHPRS provides its own implementation of [WorldEdit](https://github.com/EngineHub/WorldEdit). Visit their [documentation](https://worldedit.enginehub.org/en/latest/commands/) for more information.
These are the commands that are currently implemented:
| Command | Alias | Description |
| --- | --- | --- |
| `/up` | `/u` | Go upwards some distance |
| `/ascend` | `/asc` | Go up a floor |
| `/descend` | `/desc` | Go down a floor |
| `//pos1` | `//1` | Set position 1 |
| `//pos2` | `//2` | Set position 2 |
| `//hpos1` | `//h1` | Set position 1 to targeted block |
| `//hpos2` | `//h2` | Set position 2 to targeted block |
| `//sel` | None | Clears your worldedit first and second positions. |
| `//set` | None | Sets all the blocks in the region |
| `//replace` | None | Replace all blocks in a selection with another |
| `//copy` | `//c` | Copy the selection to the clipboard |
| `//cut` | `//x` | Cut the selection to the clipboard |
| `//paste` | `//v` | Paste the clipboard's contents (`-a` to ignore air, `-u` to also update) |
| `//undo` | None | Undoes the last action (from history) |
| `//redo` | None | Redoes the last action (from history) |
| `//rstack` | `//rs` | Stack with more options, Refer to [RedstoneTools](https://github.com/paulikauro/RedstoneTools) |
| `//stack` | `//s` | Repeat the contents of the selection |
| `//move` | None | Move the contents of the selection |
| `//count` | None | Counts the number of blocks matching a mask |
| `//load` | None | Loads a schematic from the `./schems/` folder. Make sure the schematic in the Sponge format if there are any issues. |
| `//save` | None | Save a schematic to the `./schems/` folder. |
| `//expand` | `//e` | Expand the selection area |
| `//contract` | None | Contract the selection area |
| `//shift` | None | Shift the selection area |
| `//flip` | `//f` | Flip the contents of the clipboard across the origin |
| `//rotate` | `//r` | Rotate the contents of the clipboard |
| `//update` | None | Updates all blocks in the selection (`-p` to update the entire plot) |
| `//help` | None | Displays help for WorldEdit commands |

### Redpiler

MCHPRS provides Redpiler, the redstone compiler. This allows redstone simulation much faster than otherwise possible.
While redpiler is running, all redstone connections are pre-computed, thus interaction with the world is limited in this state.
Placing or breaking blocks while redpiler is running will cause a reset and disable redpiler.

| Command             | Alias   | Description                                                                               |
|---------------------|---------|-------------------------------------------------------------------------------------------|
| `/redpiler compile` | `/rp c` | Manually starts redpiler compilation. There are several flags available, described below. |
| `/redpiler reset`   | `/rp r` | Stops redpiler.                                                                           |

| Flag                     | Short | Description                                                                                                                                                                                                             |
|--------------------------|-------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `--relaxed`              | `-r`  | Relaxed tick-boundary (settled) semantics for abstraction LUTs: short pulses that vanish before the sampling tick are not extended. Opt-in; default is exact transient semantics. |
| `--optimize`             | `-o`  | Enable redpiler optimizations. WARNING: This can, and will, break the state of your build. Use backups when using this flag.                                                                                            |
| `--io-only`              | `-i`  | Only send blocks updates of relevant input/output blocks. This includes trapdoors, lamps, note blocks, buttons, levers, and pressure plates. Using this flag can significantly reduce lag and improve simulation speed. |
| `--wire-dot-out`         | `-d`  | Consider wires in the dot shape as an output block for `-i`. Useful, for example, for color displays.                                                                                                                   |
| `--illegal-states-out`   | `-l`  | Consider wires in so-called "illegal" states as an output block for `-i`. Useful, for example, for sprite displays.                                                                                                     |
| `--wire-cross-out`       | `-c`  | Consider a redstone cross to be an output block (for sprite screens without illegal wire states)                                                                                                                        |
| `--update`               | `-u`  | Update all blocks after redpiler resets.                                                                                                                                                                                |
| `--export-dot`           | None  | Create a graphvis dot file of backend graph. Used for debugging/development.                                                                                                                                            |
| `--print-after-all`      | None  | Print out the RIL circuit after every redpiler pass. Used for debugging/development.                                                                                                                                    |
| `--print-before-backend` | None  | Print out the RIL circuit before starting backend compilation. Used for debugging/development.                                                                                                                          |

## Acknowledgments
- [@AL1L](https://github.com/AL1L) for his contributions to worldedit and other various features.
- [@DavidGarland](https://github.com/DavidGarland) for a faster and overall better implementation of `get_entry` in the in-memory storage. This simple function runs 30% of the runtime for redstone.

## Contributing
Pull requests are welcome. For major changes, please open an issue first to discuss what you would like to change.

## License
[MIT](https://choosealicense.com/licenses/mit/)
