# 高温ビレットの把持・冷却・収縮 PoC

- [追加実測：実画面・軸方向操作・接触付き熱弾性・PhysX](docs/advanced-validation.md)
- [リポジトリのミッション・共通ソルバー比較](docs/solver-matrix.md)
- [Isaac Sim 6.2への移植と合否基準](docs/isaac-sim-6.2.md)
- [アルミ円柱：冷却収縮による滑落とCSVからの3D再生](docs/aluminum-run.md)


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


