# MuJoCo Warp：円柱の直径が衝突判定まで変わるか

**形状更新は両版で確認。限界付近の持ち上げは再現しなかった。** これは単独パッケージを使ったヘッドレスの物理計算で、Isaac Simの起動試験でもCUDA性能の測定でもない。Warp CPUは[公式に開発・デバッグ用](https://github.com/google-deepmind/mujoco_warp)とされている。

## 実行

Python 3.12の新しい仮想環境を版ごとに分ける。元のMuJoCo 3.3.7環境やIsaac付属のライブラリは上書きしない。

```sh
python3.12 -m venv .venv-mjw312
.venv-mjw312/bin/python -m pip install -r requirements-mjwarp-312.txt
.venv-mjw312/bin/python -m benchmarks.mjwarp_probe --device cpu --case all --seconds 2.1 --output runs/mjw312

python3.12 -m venv .venv-mjw410
.venv-mjw410/bin/python -m pip install -r requirements-mjwarp-410.txt
.venv-mjw410/bin/python -m benchmarks.mjwarp_probe --device cpu --case all --seconds 2.1 --output runs/mjw410
```

接触のみなら `--case gate`。NVIDIA環境では `--device cuda:0` と別の出力先を指定。対象デバイスがなければ `status: device_unavailable` と終了コード2で停止し、代わりにCPUでは走らせない。初回はカーネルのコンパイルがある。出力の `native` は同じ仮想環境の通常版MuJoCo、`mjwarp` は実際にWarpで積分した値。コードは1世界・毎ステップ同期の検証用で、CUDAグラフや多数の世界を同時に扱う高速化実装ではない。[公式解説](https://mujoco.readthedocs.io/en/3.12.0/mjwarp/index.html)も、単一ケースのレイテンシと並列スループットを区別している。

## 静止テスト

床の影響がない高さで、円柱中心、爪位置、爪間隔39.995 mmを固定。画像は使わず、実際の衝突配列、局所AABB、外接球半径、接触距離、法線荷重を読む。円柱は直径40 mm、軸方向100 mm、質量固定。直径を変えるたびに主慣性を更新し、AABBと外接球は同じ寸法から再コンパイルした通常版のモデルと照合する。3.12.0の `set_const` はこの試験で外形境界を再計算しなかったため、アダプタが `geom_aabb` と `geom_rbound` を直接補正した。4.1.0は `set_const` だけで追従した。

| MuJoCo Warp / Warp | 直径縮小量 0 → 5 → 12 → 24 → 48 → 0 µm の接触点数 | 最初の最小距離 | 最初の片爪荷重 | 境界の手動補正 |
|---|---|---:|---:|---:|
| 3.12.0 / 1.17.0 | 2 → 0 → 0 → 0 → 0 → 2 | −2.438 µm | 10.106 N | 5回 |
| 4.1.0 / 1.20.1 | 4 → 0 → 0 → 0 → 0 → 4 | −2.498 µm | 10.146 N | 0回 |

5 µmはちょうど接する境界で数値上の判定が分かれ得るため、合否には使わない。接触点数は面積ではない。3.12.0は円柱対箱の多点接触が非対応で、1組あたり最大1点という警告が出た。4.1.0の同じ形状では片側2点を観測した。この差だけから動的な不一致の原因までは特定できない。

## 動的テスト

同じMJCFを各版の通常版とWarpへ入力。初期オフセット0.2 mm、水平の振れ角0.17°、摩擦係数0.18。熱条件はアルミと鋼爪とも初期500 ℃、気温25 ℃。1 ms刻みで閉じ、1.0〜1.8秒で80 mm持ち上げる。20回の法線荷重を平均して20 msごとに温度を進め、収縮ありの場合だけ次の区間に直径を戻す。CSVの要求径はこの区間で更新した熱モデルの出力、衝突径はこの区間に用いた寸法。両者には1区間差がある。定位置の爪から手に対して20 mm下がるイベントは、一定高さまで実際に持ち上がってからのみ判定する。

限界側の片爪115 µmでは通常版が持ち上げるが、Warp CPUは直径固定の時点で持ち上げを再現しない。したがって、この設定のWarpで「熱収縮が原因で落下した」とは判定できない。別の押し込み量500 µmは、法線力を増したときの比較対象であって、限界側での一致を意味しない。短時間の試験から90秒の保持や実機挙動を予測しない。

### 切り分け：XMLが同じでも許容誤差は同じではない

3.12.0／4.1.0の `put_model` は、このモデルのXMLで指定する `1e-10` を Warp側で `1e-6` に下限補正します。通常版だけを `1e-6` に変更して再試行すると、3.3.7／3.12.0／4.1.0の全てで、固定径115 µmの最終高さが約99.92–99.97 mmから約20.00 mmに変わりました。**「Warpだから持ち上がらない」とは結論できません**。このケースは許容誤差に敏感です。多点接触、実効許容誤差、ソルバー種、サブステップの実効値を揃え、固定径の対照が安定した条件で熱連成を比較します。

```sh
python -m benchmarks.native_tolerance_probe
```

[通常版3.3.7の再試験](../results/solver-matrix/native_3.3.7_tolerance.json) ・ [3.12.0](../results/solver-matrix/native_3.12_tolerance.json) ・ [4.1.0](../results/solver-matrix/native_4.1_tolerance.json)
