# ダッシュボードの比較映像：元データと再生成

[トップ](../README.md) · [資料の案内](index.md) · [検証の手順](verification-protocol.md)

映像はシミュレーションの結果です。実機の撮影ではありません。同じ行のパネルは共通の時刻で評価しますが、行どうしではモデル条件・時間窓・再生倍率が異なります。

| クリップ | 描画した量 | 描画していない量・注意 |
|---|---|---|
| MuJoCo CPU | アルミ円柱のCSVに記録された機構の姿勢・温度・衝突径の3Dレンダー。固定径・収縮・強い把持を同じカメラで並べる。 | 強い把持は最初から500 µm/爪。Warpの「途中で締め増し」とは異なる。 |
| MuJoCo Warp | 3.12.0の実計測の高さ・径・接触結果。36–50秒の1 Hz採録を線形補間した断面模式図。 | MP4/GIFの落下は1 Hzサンプル間を補間した見え方。44.148秒の着地は[物理計算のイベントログ](../results/advanced/mjwarp_isaac_real.json)の値。微小な径変化は数字のみ。 |
| PhysX単体 | 円柱中心高さの13個の観測時刻と直径変更の指令を共通時計で描画。基準・1 µm・24 µmの比較。 | 1/10速、サンプル間は補間。保持済みの状態から外部指令で縮小、熱伝導なし。 |
| Newton VBD | 3秒の加速冷却試験を再実行し、外周節点から求めた径変化、中心高さ、荷重、温度を同時に表示。 | 重心補正付き。2.10秒以降は熱時計128倍。形状の局所変形を描いた動画ではなく、断面模式図。 |
| 熱弾性FEM | 静的な爪反力を0–90秒で比較。 | 移動や落下を解かないモデルなので、動画なし。 |

## 再生成

Python 3.12の実行環境で Pillow を追加。MP4生成には FFmpeg/libx264。日本語の描画には Noto Sans CJK JP が必要です。

```sh
# Warp: コミット済み1 Hz時系列から作る
python -m benchmarks.render_warp_dashboard --output media

# PhysX: コミット済み観測値から作る
python -m benchmarks.render_physx_pad --input results/advanced/physx_pad_1ms.json --out media/physx_pad --mp4

# FEM: コミット済み時系列からSVGを作る。InkscapeがあればPNGも出力
python -m benchmarks.plot_contact_fem --input results/advanced --output media/contact_fem
```

Newton VBDは [収縮あり](../media/data/newton_accelerated.csv.gz)・[形状固定](../media/data/newton_accelerated_fixed.csv.gz)の時系列を解凍して直接描画するか、[バージョン固定の仮想環境](advanced-validation.md) で下記のように再計算します。

```sh
python -m benchmarks.newton_dynamic --case accelerated --output runs/vbd_acc
python -m benchmarks.newton_dynamic --case accelerated_fixed --output runs/vbd_fixed
python -m benchmarks.render_newton_dashboard runs/vbd_acc/accelerated.csv runs/vbd_fixed/accelerated_fixed.csv media/newton_vbd.gif
ffmpeg -y -ignore_loop 1 -i media/newton_vbd.gif -c:v libx264 -crf 27 -pix_fmt yuv420p media/newton_vbd.mp4
```

MuJoCo CPUは、同じアルミ円柱の標準3条件を計算してから描画します。映像では長い保持時間を圧縮し、落下付近を遅く表示します。映像のシミュレーション時計を確認してください。

```sh
python simulate_aluminum.py --seconds 90 --output runs/aluminum
MUJOCO_GL=egl python -m benchmarks.render_cpu_dashboard runs/aluminum --out media/cpu_compare
```

