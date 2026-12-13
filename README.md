# 高温アルミビレット｜ソルバー比較ダッシュボード

[目的](#目的) · [映像](#映像で比較) · [検証方法](#検証方法) · [判定](#検証の判定) · [資料マップ](#資料マップ)

## 目的

高温のビレットを搬送しながら、**爪の開閉・形状・ロボットの動きを変えたときに、冷却と収縮が保持をどう変えるか**を検証する。最終用途はIsaac Sim 6.2上での操作中の評価です。

![加熱アルミ円柱を掴む、空気と爪に熱が移る、径が縮む、摩擦で支えきれない場合に滑る。荷重と伝熱・収縮は閉ループ。](media/site/purpose.svg)

各数値はモデル内の結果で、実機の落下時刻や安全判定には使えません。

## 映像で比較

各クリップの**中**で、同じ条件の対照を横並びにしています。クリップ同士では接触モデル・時間・再生速度が異なります。GIFはその場で見られ、MP4は開いて再生できます。

| **MuJoCo CPU：3Dレンダー** | **MuJoCo Warp：測定データの模式再生** |
|:---|:---|
| <img src="media/cpu_compare.gif" alt="MuJoCo CPU：固定径、収縮、強い把持を並べた3D比較" width="430"> | <img src="media/warp_compare.gif" alt="MuJoCo Warp：固定径、収縮、締め増しの高さを測定時系列から並べて再生" width="430"> |
| 固定径で保持／熱収縮で **42.504秒に20 mm下降**／**最初から強く把持**して保持。実計算した姿勢と温度を同じカメラで描画。[MP4](media/cpu_compare.mp4) ・ [元の試験](docs/aluminum-run.md) | 固定径で保持／熱収縮で **44.148秒に着地**／**途中の締め増し**で保持。CPU版Warp 3.12の1秒サンプルを補間。 [MP4](media/warp_compare.mp4) ・ [計測](results/advanced/mjwarp_isaac_real.json) |
| **PhysX単体：測定データの模式再生** | **Newton VBD：測定データの模式再生** |
| <img src="media/physx_pad.gif" alt="PhysX単体：直径変更なし、1 µm縮小、24 µm縮小の比較" width="430"> | <img src="media/newton_vbd.gif" alt="補正付きNewton VBD：加速冷却時の収縮ありと無荷重形状固定の比較" width="430"> |
| 0／1 µmでは保持、24 µmの寸法ステップで落下。保持済みの状態から開始し、熱伝導は解いていない。遅くして再生。 [MP4](media/physx_pad.mp4) ・ [計測](results/advanced/physx_pad_1ms.json) | **補正付きVBD・熱時計128倍**。冷却条件を揃え、無荷重形状を変えると落下、固定すると保持。通常の落下時刻ではない。 [MP4](media/newton_vbd.mp4) ・ [計測](results/advanced/newton_vbd_acc.json) |

## 検証方法

![自由収縮、固定爪の接触、搬送・保持、操作と速度を順に確認。固定径・熱収縮・締め増しを対照にする。](media/site/validation.svg)

[入力、観測値、判定の違いを見る](docs/verification-protocol.md)

## 検証の判定

**✓ 確認**：その行の条件で再現。 **✗ 不成立**：実行したが狙った結果にならない。 **— 未検証**：実行していない、または実行環境で止まった。「確認」は実機や他バックエンドでの再現を保証しません。

| 対象 | 確認できたこと | 不成立・未検証 |
|:---|:---|:---|
| **MuJoCo CPU** | ✓ 実際の衝突径を更新し、保持と滑落を比較。Linux GUIの開閉・昇降・軸移動、OpenUSDへの姿勢・温度・荷重反映も確認。 [ログ](results/advanced/mujoco_bridge_motion.json) | ✗ 限界の締め量では20 msの段差指令だと持ち上がらず、1 ms補間で成立。— macOSのGUIは未実行。 |
| **MuJoCo Warp 3.12／4.1** | ✓ 爪との接触を**片側2点で近似**すると、加速なしの50秒で保持・滑落・締め増しを両版で再現。 [3.12](results/advanced/mjwarp_isaac_real.json) ・ [4.1](results/advanced/mjwarp_latest_real.json) | ✗ 元の円柱対箱のままでは限界条件で持ち上がらず、許容誤差を揃えても不成立。3世界のCPU計算は実時間未達。— CUDA未検証。 |
| **PhysX単体（CPU）** | ✓ 子コライダーを作り直し、親の姿勢・速度を維持。24 µm縮小で保持解除、0／1 µmで保持。 [計測](results/advanced/physx_pad_1ms.json) | ✗ USDの半径属性だけでは衝突形状が更新されない。反力は刻みに強く依存し、定量的な把持力は未確認。 |
| **Newton VBD／XPBD** | ✓ VBDで四面体と接触の実変化。重心並進を別に積分する補正付きでは、**加速冷却**で落下、無荷重形状の固定対照で保持。 [結果](results/advanced/newton_vbd_acc.json) | ✗ 無補正VBDは床を貫通。同条件のXPBDは四面体の接触ゲート不成立。— VBDの通常速度での長時間／GPU検証は未実行。 |
| **3D熱弾性FEM** | ✓ 爪との法線接触を含む実変形。代表条件で **43.78秒**に静止摩擦による支持余裕がゼロ。 [結果](results/advanced/contact_fem.json) | — 準静的参照で、運動・滑落を解いていない。**落下映像なし**。 |
| **Isaac Sim 6.2／RTX** | ✓ Kitの外で、操作→外部MuJoCo→表示用OpenUSDを実測。 [OpenUSD](results/advanced/usd_live_stage.json) | — **Isaac本体での物理・描画統合、RTX性能は未検証。映像なし**。本体の起動はEULA未同意で停止。 |

### FEMの参照グラフ（動画ではありません）

![対向2爪の法線力と静止摩擦の支持限界。標準条件は43.78秒で限界を下回り、径固定と増し締めは保持余裕あり](media/contact_fem.png)

### 次に確認すること

まずIsaac Sim 6.2に**外部MuJoCo CPU＋表示用OpenUSD**をつなぐ。Isaac側で接触を解く場合は、単体PhysXで確認した**子コライダーだけを更新する方式**を、把持力・刻み幅の対照つきで再検証する。[移植の合否基準](docs/isaac-sim-6.2.md) ・ [追加実測と再現コマンド](docs/advanced-validation.md) ・ [共通ソルバー比較](docs/solver-matrix.md) ・ [オリジナルのアルミ円柱試験](docs/aluminum-run.md)

## 資料マップ

![まず結果、方法と根拠、再現コード、Isaac Simへの移植。docsは解説、resultsは計測、benchmarksは実行コード、assetsは入力モデル。](media/site/reading-map.svg)

| 知りたいこと | 資料 |
|:---|:---|
| どんな比較をした？ | [検証手順と判定](docs/verification-protocol.md) |
| 数字の根拠・映像の元データは？ | [追加実測](docs/advanced-validation.md) · [映像の再生成](docs/dashboard-media.md) |
| 同じ条件で試せる？ | [ソルバー比較と実行](docs/solver-matrix.md) · [入力モデル](assets/) · [再現コード](benchmarks/) |
| 次に何を確かめる？ | [Isaac Sim 6.2への移植](docs/isaac-sim-6.2.md) |

[ファイルの役割と資料の総目次](docs/index.md) · [ローカル閲覧用ダッシュボード](site/README.md)

<details>
<summary>セットアップ・操作・鋼ビレットの既存ガイド</summary>

ロボットハンドで高温の鋼ビレットを閉じて持ち上げ、**把持荷重 → 接触熱抵抗 → 冷却 → 幅方向の収縮 → 把持荷重**を閉ループで計算する最小モデル。実機設備や安全審査の設計値ではなく、連成の成立と感度を見通すための試作です。

## アルミ円柱をその場で計算する

```sh
python -m benchmarks.live_mujoco --output runs/live_mujoco
# macOS の操作画面（先に下の依存をインストール）
mjpython -m benchmarks.live_mujoco --viewer --pad-mm 40
```

Gで把持、A/Dで開閉、W/Sで昇降、Q/Eで軸方向移動、Oで開放。CSVは出力であり、入力には使いません。
`--pad-mm 10` は別の爪寸法で開始します。手動ビューアーはLinuxのGLFWでキー入力と動きまで検証。macOSでは未検証です。
過去の鋼ビレット再生は、下の「実行」を参照してください。

## 実行

Python 3.12（Apple Siliconではarm64版）と端末が必要。標準の連成モデルはMuJoCo CPUで実行できます。別ソルバーの検証方法は[共通ソルバー比較](docs/solver-matrix.md)を参照してください。MuJoCoの剛体接触は標準のNewton方式（NVIDIAのNewtonプロジェクトとは別物）です。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python simulate.py --seconds 30 --output runs
```

Macで画面付きにする場合は、MuJoCoのmacOS向けランチャーを使います。

```sh
mjpython simulate.py --case nominal --seconds 10 --view
```

Linuxの画面付き環境では `python` で同じコマンドを使えます。ヘッドレスLinuxでMP4を作る場合はFFmpegを入れ、`MUJOCO_GL=egl python render_demo.py`。計算だけならOpenGLは不要です。比較画像を再作成する場合は `python -m pip install -r requirements-plot.txt && python plot_results.py runs`。CSVには左右の力、熱抵抗、熱流、表面・中心・平均の温度、ビレット幅とリフト高さが入ります。

## 何を計算しているか

- **mechanical.py / assets/**：直交型の簡易搬送ロボット、左右対向二爪、自由なビレット。爪が閉じて実際の摩擦で持ち上げる。荷重は各爪とビレットのMuJoCo接触法線力を合計した値。ビレットの有効表面を温度で更新し、把持距離へ戻す。
- **thermal.py**：高温の鋼ビレットを幅方向に離散化し、接触域とその周辺の温度を二列の有限体積モデルで計算し、列間の熱の広がりも近似する。左右の爪への熱流と空気への放熱を追跡する。閉ループには代表幅を使用。
- 初期設定は鋼40×40×100 mm、1.248 kg、1000 °C、周囲25 °C。爪の幾何学的なパッド面積は片側1,200 mm²、熱モデルの有効接触面積は片側400 mm²（仮定）。材料定数や表面性状は鋼種・酸化スケール・温度に合わせて同定していない。
- 各ケースは同じロボットで動かし、熱伝達だけを変更する。 `open_thermal` は**把持はするが接触熱流を無効**にした比較用（空中自由冷却とは異なる）。`high_resistance` は公称伝達率の0.25倍、`low_resistance` は4倍。 `--no-feedback` は熱計算を続けるが力学側の幅更新を切って比較する。

`R_c=1/(h_c A)`。圧力は爪ごとの法線力を仮定した接触面積で割った値で、圧力に応じた `h_c` は経験式。熱抵抗が大きいほど通常は爪への熱流が減る。収縮は熱抵抗が直接起こすのではなく、**温度低下に対する熱ひずみ**。幅は初期の高温寸法を基準とし、幅方向の温度分布から線膨張の縮みを推定する。

## 限界と次の検証

幅の戻し込みは幾何学的な近似。局所の反り、熱応力、弾塑性変形、相変態、真の接触面積の成長は解いていません。フィードバックの荷重変化も爪の剛性・制御条件に依存します。VBDは機械変形の次候補で、**熱伝導・界面熱抵抗・熱ひずみは別途連成が必要**です。反りや熱応力が判断に必要なら、まず熱弾塑性FEMで計測と突き合わせます。

実験では、爪の押付け荷重、接触時間、ビレット表面と爪裏面の温度を同期記録し、熱伝達率を同定した条件とは別の荷重・時間で冷却曲線を検証するのが次の一手。収縮の絶対値は検証前に現場判断へ使わないでください。

- [MuJoCo Python API](https://mujoco.readthedocs.io/en/3.3.7/python.html)
- [Newton VBD公式資料](https://newton-physics.github.io/newton/latest/solvers/vbd.html)

[30秒のシミュレーション結果](docs/results.md) ・ [ソルバー選定メモ](docs/solver-notes.md)

### 計算した温度を動画で確認

![温度バー付きの30秒後の断面と3D把持モデル](results/billet-thermal.png)

```sh
python -m pip install -r requirements-plot.txt
MUJOCO_GL=egl python render_thermal.py --seconds 30 --output runs/billet-thermal.mp4
```

上はEGL対応のヘッドレスLinux向け。FFmpegが必要です。生成物はMP4と同名の最終フレームPNG、時刻付きの温度・熱流CSVです。作図は `simulate.py` の連成計算を読み出すだけで、描画用の温度曲線を作っていません。

左の3Dはビレットの体積平均温度、右は爪間方向の接触帯と周辺の温度（2列の計算モデル）を、同じ固定の°Cスケールで表示します。爪はそれぞれモデル内の代表温度。局所の3次元温度場ではなく、灰色の輪郭や離れて見える隙間も寸法測定には使えません。`--case open_thermal` では同じ把持動作で接触熱伝達だけを止め、爪への熱移動が0になることを確認できます。これは実測による温度精度の検証ではありません。

</details>

