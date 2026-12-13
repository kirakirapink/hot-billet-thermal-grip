# リポジトリの案内

[トップに戻る](../README.md) · [検証の手順](verification-protocol.md) · [Isaac Sim 6.2への移植](isaac-sim-6.2.md)

![結果から方法と計測、再現コード、Isaac Simへの移植へ進む資料マップ](../media/site/reading-map.svg)

## 何を知りたいかで選ぶ

| 知りたいこと | 開くもの | 何が書かれているか |
|---|---|---|
| まず動きを見て候補を絞りたい | [トップの横並び映像と判定](../README.md#映像で比較) | 保持・滑落の同期比較。3Dレンダーと測定データの模式再生を区別。 |
| 何をもって「確認」と言ったのか | [共通の検証手順](verification-protocol.md) | 自由収縮、固定爪、搬送・保持、速度の4段階。対照と判定条件、切り分け方。 |
| アルミがどれだけ縮み、なぜ支えられなくなるか | [アルミ円柱の考え方](aluminum-method.md) · [円柱の基準試験](aluminum-run.md) | 保持の手計算、温度・接触熱抵抗の仮定、収縮量と滑落の挙動。 |
| ソルバーごとに条件と結果を照合したい | [共通ソルバー比較](solver-matrix.md) · [追加実測](advanced-validation.md) | 条件・バージョン・合否、定量ログ、温度と接触の違い。追加実測には GUI、OpenUSD、補正付きVBD、FEM、PhysXがある。 |
| Warpの片側2点接触について知りたい | [Warpの近似と再現](mjwarp-line.md) | 元の接触では不成立だった条件と、近似への変更、CPUでの50秒対照試験。 |
| メディアと計測値を再生成したい | [映像の元データと生成コマンド](dashboard-media.md) | GIF・MP4・FEMグラフの元データ、描画した量、再生倍率や補間の扱い。 |
| 次にIsaac Sim 6.2で何を試すか | [移植手順と合否基準](isaac-sim-6.2.md) | 外部ソルバー経路、Kit側の接触更新候補、RTX上の判定。単体PhysXで通った範囲とIsaac本体で未検証の範囲を区別。 |

## ファイルの役割

| 場所 | 役割 | 代表例 |
|---|---|---|
| [`assets/`](../assets/) | シミュレーターの入力。機構・爪・ビレットの形状や拘束。 | [円柱と把持機構のMJCF](../assets/cylinder_grip.xml) |
| [`benchmarks/`](../benchmarks/) | 実行用スクリプト。力学、熱、外部指令を実行してログを出す。 | [連成試験](../benchmarks/live_mujoco.py) · [外部操作口](../benchmarks/live_bridge.py) · [一括実行](../benchmarks/run_matrix.py) |
| [`results/`](../results/) | 判定の根拠。時系列、観測した変数、比較条件を保存。 | [共通比較](../results/solver-matrix/) · [追加実測](../results/advanced/) |
| [`media/`](../media/) | 読者が見比べるための派生物。GIF・MP4・図。 | [3D比較映像](../media/cpu_compare.mp4) · [FEMグラフ](../media/contact_fem.png) |
| [`docs/`](./) | 方法、根拠の読み方、再生成の手順と制約。 | この案内 |
| [`site/`](../site/) | クローン内で開ける閲覧用ページ。データ・映像はリポジトリの同じファイルを参照。 | [ページソース](../site/index.html) |

`assets/` が入力、`results/` が検証の証拠、`media/` はそれを見やすくしたものです。新しい試験を足すときは、まず条件と実測を保存し、判定と映像には試験範囲・バージョン・デバイスを書きます。落下時刻を比較する場合は、滑り始め・20 mm下降・着地のどれかを明記します。
