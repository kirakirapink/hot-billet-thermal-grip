# MuJoCo Warp：円柱の把持を片側2点で近似する

同じ高さまで持ち上げてから、①直径を固定、②冷却による直径変化を衝突形状まで反映、③②に増し締めを追加、の3条件を同時に解く。既定は熱・力学とも50秒。**実機の落下時刻を予測した値ではない。** 実行確認は [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) のCPUデバイスで、CUDAやIsaac Sim本体ではない。

## 再現

リポジトリ直下で実行する。本体用環境とは分ける。

```sh
python3.12 -m venv .venv-mjw
. .venv-mjw/bin/activate
python -m pip install mujoco==3.12.0 mujoco-warp==3.12.0 warp-lang==1.17.0 numpy==2.5.5
python -m benchmarks.mjwarp_line --device cpu --seconds 50 --output runs/mjw
python -m benchmarks.mjwarp_line_check --summary runs/mjw/summary.json --output runs/mjw/checks.json
```

4.1系は別の仮想環境でインストール行を `python -m pip install mujoco-core==4.1.0 mujoco-warp==4.1.0 warp-lang==1.20.1 numpy==2.5.5` に置き換える。初回JITには時間がかかる。短縮確認の `--seconds 5 --thermal-factor 20` は2秒後から**熱だけ20倍**進むため落下時刻の比較には使わない。端末間のコマンド試験を省く場合は検査に `--gate-only` を指定。

## 何を計算したか

- アルミφ40 × 100 mm、質量0.3393 kg。初期温度は両爪・材料とも500°C、周囲25°C。初期偏心0.20 mm、傾きの大きさ0.17°。鋼製平爪は幅40 mm、高さ30 mm。摩擦係数0.18、各爪90 kN/m、初期押し込み指令115 µm/爪、上昇80 mm。
- 床と接するのは有限長の円柱。爪との接触だけは同じ自由剛体の軸上 ±11.55 mm に置いた半径同一・質量ゼロの球で代表する。2点の位置は一様な線荷重の二次モーメントを再現するガウス点だが、接触力そのものはソルバーが個別に求める。固定拘束や転がりブレーキはない。大きい軸方向のずれ、端の引っ掛かりや大傾斜はこの近似の適用外。
- 力学1 ms。20 msごとに反力の平均から接触熱伝達を計算し、断面の平均温度から次の区間の直径を得る。質量・長さは固定し、半径、衝突用境界、慣性を同時更新。固定径条件でも熱は計算する。増し締めは径が15 µm縮んだ時点から40 msかけて160 µm/爪へ。
- 検査は姿勢と開口39.995 mmを固定し、径40 mmで4接点、12～48 µm縮小で0、復元で4を確認。さらに実際の `python -m benchmarks.mjwarp_line_bridge --device cpu` をJSONLで操作して把持・上昇・軸方向38 mmの移送・開放・着床を検査。1命令は物理20 ms分で、応答が20 ms以内に届く保証ではない。
- 元の円柱対箱は同じ押し込みだとWarpで持ち上がらない。`python -m benchmarks.mjwarp_tolerance --include-default` で固定径2.1秒を別検証できる。許容誤差を1e−10へ狭めるだけでは改善しなかった。今回の成功は**接触形状を近似モデルに変更した場合**に限定する。
