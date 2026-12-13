# 追加実測：表示、操作、実変形、ランタイム

[トップ](../README.md) · [資料の案内](index.md) · [検証の手順](verification-protocol.md)

目標は同一ビレットに対する「温度 → 寸法・変形 → 接触 → 力・運動」の循環を、どこまで**実行して確認できたか**を分けること。以下の「支持」はモデル内の予測であり、実設備に対する設計値・安全判定ではない。

## MuJoCo CPU：画面、外部入力、熱の対照

- LinuxでMuJoCoのGLFW GUIを実際に開き、合成X11キー操作で締め増し・昇降・軸方向移動・開放。物理演算のテレメトリから、ビレットを90 mm超まで上げ、手は80 mmの高さ指令・軸方向−20 mmの位置にいるまま、開放するとビレットだけ約20 mmの床上まで戻ることを検証。macOSのグラフィックス環境は未実行。[テレメトリ](../results/advanced/mujoco_live_gui.json)
- [描画試験](../results/advanced/live_capture.png)はCSVの再生ではなく、別のEGL実行で温度・接触力・姿勢を同時に計算して、同じ運転で5.00秒の保持と6.50秒の開放後を撮影したもの。ビレットの色は体積平均、下の帯は表面32区画と共通の25–500°Cスケール。赤一色に近い場合でも、数値の温度・衝突径は別に確認できます。640×384のソフトウェア描画を40 msごとに入れ、6.5秒の運転を5.49秒（1.18倍速）、演算p95 12.26 ms、描画p95 23.38 ms。描画・演算は同じプロセス、GUIのスケジューリング保証ではありません。
- [別プロセスの入力試験](../results/advanced/mujoco_bridge_motion.json)では、20 msごとに照合。爪の締め115 µm/側・同温条件では、20 msの指令を段差で保持すると持ち上がらず、内部1 msで線形補間すると約99.92 mmまで持ち上がった。外部制御の刻みは無視できない。
- 500 µm/側の同じ締め条件で、−38 mmを2秒で滑らかに動かすとビレットは−38.06 mm、同位置に一気に指令すると−10.96 mmで、保持は続いたが相対的に約27 mm滑った。爪が端より外になる試験では持ち上がらず、爪への熱移動もゼロ。端の伝熱は、軸方向に投影した近似重なりと実測の法線荷重を使用。大きな傾きや端面との接触は熱モデルで校正していない。
- 500 µm/側・8秒の静止同士の比較で、ビレット→爪の熱移動は同温500°C爪で約0.31 J、25°C爪で約505 J。実際の衝突径の変化はそれぞれ4.60 µmと6.07 µm。爪の温度を変えた以外は同条件。端の熱流と蓄熱に対するエネルギー残差もJSONに記録。

実行例（仮想環境の `python` を使用）：

```sh
python -m benchmarks.bridge_motion_validation
# Linuxの専用Xディスプレイ、GUI用GL、xdotoolを用意
xvfb-run -a bash benchmarks/check_gui_linux.sh
# EGLで別レンダー。Pillowを追加
python -m pip install Pillow
MUJOCO_GL=egl python -m benchmarks.live_capture
```

JSON Linesの `reset` に `jaw_start_c` と `interpolation`（`hold` または `linear`）、`step` に `reach_m`（−0.08〜0.02 m）を追加。飽和・軌道計画のための接続口であり、一般の多関節アームの運動学やIsaac Kit側UIはまだ接続していない。GUIはキー目標と実指令を分け、各20 ms内でも補間。

### OpenUSD を表示側にした実行

`python -m pip install usd-core==26.5` の上で `python -m benchmarks.usd_live_stage`。起動した別プロセスに325回の20 ms指令を送りながら、表示用OpenUSDステージへ反映。書き出し・再読込後に径、姿勢、温度、左右力、表面32点を力学側の値と照合。保持時の中心高さ99.95 mm、開放後20.00 mmを確認。Stageは意図的に物理スキーマを持ちません。[ログ](../results/advanced/usd_live_stage.json)。Isaac KitではなくOpenUSD Pythonで実行しましたが、表示の更新経路を切り出した実動テストです。

## 熱弾性FEM：爪がある状態の実変形

3D四面体の変位方程式と、対向爪の押し付け・節点離間を相互に解き、接触力を20 msごとに熱モデルへ反映。中心対称・軸と爪の位置が揃った試験で、接触は対向する線上。動的な転がり・落下・塑性は解かない。

- 115 µm/側の条件で、静的な摩擦の支持限界を最初に下回るのは**43.78秒**。まだ両爪は接触中、法線力約9.25 N/側、負荷状態のX径の収縮約24.54 µm。固定熱ひずみ対照と25秒で再締結した対照は90秒以内に限界を下回らず、5秒で開く対照は接触が消失。
- 同条件で爪を25°Cから始めると39.40秒、絶熱した場合は43.82秒。空力やマニピュレータの実機制御を表す結果ではない。
- 8/16/24のメッシュ設定で43.76/43.78/43.78秒、熱更新40/20/10 msで43.80/43.78/43.78秒。固定爪39.995 mmのゲートは、n=8で接触点5→0→0→5（n=16では9→0→0→9）。点・線の力の配分はメッシュ依存のため、その個別値を実験に転用しない。

`OPENBLAS_NUM_THREADS=1 python -m benchmarks.contact_fem --output runs/contact_fem`。[計測JSON](../results/advanced/contact_fem.json) ・ [1秒ごとの時系列](../results/advanced/contact_fem.csv.gz)

## NVIDIA PhysX：USD属性のローカル更新を物理量で判定

Isaac Sim 6.2.0.0は公式のCPU起動経路も試したが、Kitを開始する前にEULA未同意で停止。代わりに **NVIDIA standalone ovphysx 0.8.1** を同じLinux CPUで実行。Kit内の結果ではない。

- 床に円柱を置き、稼働中にUSD半径を変更し、`update_from_ovstage` 後に物理テンソルの重心高を測定。半径の書き込みは読めるが、期待する300/12/6 µmの応答は約0/0/0.002 µm。一方、変更後の半径で別シーンを作れば299.999/12.025/6.026 µmを検出。計測感度の問題ではない。
- 円柱刻み0.5 ms、球・カプセルでも同じ傾向。この結果で否定できるのは「**このUSD属性更新ルートが、既存のPhysXの衝突形状をそのままリサイズする**」という仮定。物理形状の再作成や別のランタイムAPI、Isaac Kit本体のすべてを否定しない。
- スクリプト `benchmarks/ovphysx_rigid_gate.py`。専用venvに `ovphysx==0.8.1.45833638316 physx-usd-schemas==25.11.2.72696984 warp-lang==1.19.0 numpy==2.5.5` をインストールし、円柱の例 `python -m benchmarks.ovphysx_rigid_gate --shape Cylinder --dt .001 --output runs/physx_cylinder.json`。今回のような否定結果では終了コード2。
- [円柱1 ms](../results/advanced/physx_Cylinder.json) ・ [0.5 ms](../results/advanced/physx_Cylinder05.json) ・ [球](../results/advanced/physx_Sphere.json) ・ [カプセル](../results/advanced/physx_Capsule.json) ・ [Kit起動ログ](../results/advanced/isaac62_cpu_launch.json)

### 子コライダーの拡縮・再作成は通った

同じPhysX単体で、親の剛体Xformと子の円柱コライダーを分け、子の半径方向スケールのみ変更。ステージを再ロードせず形状を再作成する経路では、床上の半径変化300/12/6 µmを1 msで299.9995/11.9992/5.9996 µm、0.5 msでも300/12/6 µmの近傍で検出。自由落下・回転を含む別試験で、編集直前直後の親の位置、姿勢、並進・角速度は計測上変化せず、次のステップの重力速度変化も継続した。キャッシュされた物理tensor viewは再作成で無効にされる場合があるため、試験では取得し直します。接触キャッシュ、力の過渡応答、衝突領域別の把持は別試験。

[1 ms](../results/advanced/physx_child_1ms.json) ・ [0.5 ms](../results/advanced/physx_child_0p5ms.json)。別の `rest-offset` 経路は形状・質量・熱ひずみを変更しない接触位置の代理。0.5 msでほぼ許容差内、1 msでは沈静後のばらつきが2 µm基準を超えたため、形状の代理として第一候補にしない。[1 ms](../results/advanced/physx_rest_offset_1ms.json) ・ [0.5 ms](../results/advanced/physx_rest_offset_0p5ms.json)

```sh
python -m benchmarks.ovphysx_child_gate --dt .001 --output runs/physx_child.json
python -m benchmarks.ovphysx_pad_gate --dt .001 --output runs/physx_pad.json
python -m benchmarks.ovphysx_contact_gate --dt .001 --output runs/physx_contact.json
```

さらに39.995 mmの対向爪で、初期φ40×100 mmの円柱を高さ100 mmに保持済みの状態から開始。t=0.20秒で子コライダーを変更し、0/1 µm収縮では0.60秒まで保持、24 µm収縮では爪との隙間が生まれ落下。1 ms刻みでzはt=0.25/0.30/0.35秒に87.83/51.15/19.99 mm。編集時の剛体姿勢・速度の連続性も確認。0.5 ms、0.2 msでも支持／落下を切り分け。**ここは寸法を外から与えた、保持後の接触ゲート**。掴み上げ・熱伝導・力のフィードバック全体をIsaac本体で検証したわけではありません。[1 ms](../results/advanced/physx_pad_1ms.json) ・ [0.5 ms](../results/advanced/physx_pad_0p5ms.json) ・ [0.2 ms](../results/advanced/physx_pad_0p2ms.json)

爪の物理接触力もテンソルから測定。1 msでは変更前に約265 N/側、24 µm縮小後0.01秒でほぼ0 N、着地後は床が約3.328 Nを支持。**一方0.5 msでは変更前の力が約1,062 N/側に増えた**。剛体の初期食い込みを押し戻す力が刻みに強く依存するため、ここから把持力は推定できません。接触が消えて落下することと、力の大きさが正しいことは別の合否。[1 ms](../results/advanced/physx_contact_1ms.json) ・ [0.5 ms](../results/advanced/physx_contact_0p5ms.json) ・ [0.2 ms](../results/advanced/physx_contact_0p2ms.json) ・ [0.1 ms](../results/advanced/physx_contact_0p1ms.json)

## Newton VBD：重力・動く爪・実変形・熱伝達

Newton 1.6.1/CPUで実行。**素のVBD構成では0.08秒で床を貫通し不成立。** 以下の成果は、接触反力による重心並進を分けて積分する独自補正＋VBD四面体の解であり、無補正VBD単独でもIsaac本体での検証でもありません。

- φ40×100相当、80 mmの昇降、115 µm/側。3秒保持で重心約99.03 mm、片爪約10.35 N、温度498.55°C、熱が要求する径収縮1.736 µm、実節点の対向径変化1.747 µm。2.1秒に開放すると最後は19.99 mmの床上。
- 同温爪の約−0.002 Jに対し、25°C爪では3秒でビレットから左右爪へ合計48.84 J。基準の運転は3秒で、加速なしの90秒級のVBD運転や塑性は未検証。
- 保持後に熱時計だけを128倍にした別実験では、爪を開かず、力学2.46秒（熱時計48.18秒）で実径約25.47 µm減、法線力約9.29 N/側。その後両爪との接触を失って床へ戻った。同じ加速冷却でも無荷重形状を固定した対照は98.83 mmに保持。刻み0.5 msでも保持を失った。加速した時刻は実時間の落下予測に使わない。[連成](../results/advanced/newton_vbd_acc.json) ・ [形状固定対照](../results/advanced/newton_vbd_accfix.json) ・ [0.5 ms](../results/advanced/newton_vbd_acchalf.json)
- 20 ms更新のCPU p95は約166 ms。描画以前に現在の単体CPU構成はリアルタイムに届かない。[計測JSON](../results/advanced/newton_dynamic_1p6p1.json)

`python -m benchmarks.newton_dynamic --case all --output runs/newton_dynamic`（Newton 1.6.1 / Warp 1.17.0 専用venv）。

## MuJoCo Warp：実形状を残し爪接触表現を変更

基準円柱の質量、慣性、端面、床衝突を維持し、左右爪に当たる外周だけを円柱母線上の二つの局所球で近似。元の解析円柱同士の接触と完全同等ではありません。MuJoCo Warp 3.12.0/4.1.0のCPUで、前回持ち上がらなかった115 µm/側でも持ち上がった。

20倍の熱時計（持ち上げ完了後のみ）で早めた対照では、両版とも径固定なら保持、径に熱収縮を入れると4.325秒に手に対して20 mm下降、4.410秒に床へ到達。15 µm縮んだ時点で+45 µm/側の締め増しを入れる対照は保持した。これらの秒数は意図的に冷却を加速した機械時計であり、通常の落下時刻ではありません。[3.12](../results/advanced/mjwarp_isaac_fast.json) ・ [4.1](../results/advanced/mjwarp_latest_fast.json)
両版で同じ [JSON Lines 操作口](../benchmarks/mjwarp_line_bridge.py) をサブプロセスとして実行。4秒分（200指令）で保持約99.98 mm、手の軸移動−37.98 mmに追従し、開くと約20.00 mmへ落下。[3.12](../results/advanced/mjwarp_isaac_bridge.json) ・ [4.1](../results/advanced/mjwarp_latest_bridge.json)。CUDAデバイス指定に対応するが、この実行環境はCPUのみ。元の多点接触が不要と結論したわけではなく、円柱外周の局所的な代理に切り替えた結果です。
通常の熱時計（加速なし）でも3.12.0と4.1.0の両方で50秒×3条件を実行。径固定と途中の締め増しは約99.97 mmを維持、収縮だけの条件は41.442／41.446秒に1 mm滑り、44.063秒に20 mm下降、44.148秒に着地。20 mm下降時の衝突径変化は24.65 µm。3つの世界をCPUで並列に更新した測定は50秒に約261／268秒（ヘッドレス）。物理が再現できても、このCPU設定は実時間に届かず、GPUへ移した速度は未測定。[3.12、加速なし](../results/advanced/mjwarp_isaac_real.json) ・ [4.1、加速なし](../results/advanced/mjwarp_latest_real.json) ・ [1秒サンプルの時系列](../results/advanced/mjwarp_real_1hz.csv.gz)

```sh
python -m benchmarks.mjwarp_line --device cpu --seconds 50 --thermal-factor 1
python -m benchmarks.mjwarp_line_check
```

[Warpの接触モデル・実行と検証の詳細](mjwarp-line.md)

## Isaac Sim 6.2への判断

短期：入力→外部MuJoCo CPU→描画用OpenUSDの往復は、Kitの外で実際に通ったため、まずこれを統合する。形状がほぼ均一なら物理形状を縮める簡略モデルから始める。Kitネイティブ側は、単体PhysXで通った **「親の剛体は残し、子コライダーだけ再作成」** を最初に同じテストで再確認する。熱ひずみを入れた実変形や局所応力が判断を変える場合はFEMを参照解にし、動的VBDの数値安定性・速度を別途改善。RTX上の性能、Kit上での物理・描画統合は、CPUの実測からは保証できない。

