# 収縮の見方とソルバーの選び方

**今回の問いは「同じ把持動作でも、爪への熱の逃げやすさで幅と把持力が変わるか」。** その比較には、接触力を計算する MuJoCo と、温度から自由収縮量を計算する熱モデルを組み合わせる。局所のへこみや残留応力まで予測できるわけではない。

## どの差を見るか

- `nominal` − `open_thermal` の収縮量差：**爪への伝熱を有効にしたときの増分**。後者も把持し、接触中の領域は外気にさらさない。両方に放射・対流があるので、総収縮をすべて爪の影響とは見なせない。
- `nominal` と同じ設定で `--no-feedback` の有無を比較：**熱収縮が把持力に戻る影響**。別の出力先を指定し、同じ時刻の左右の力と爪間距離を比べる。位置指令で把持する場合と力を一定に保つ場合では、主に変化する量が異なる。
- `low_resistance` と `high_resistance`：同じ圧力での伝熱率を変える感度試験。荷重自体が応答し、伝熱率には上限もあるので、熱流や収縮が設定倍率に比例するとは限らない。

## 何を連成しているか

1. **接触 → 荷重**。MuJoCo は点接触を解く。左右別に、対象の爪とビレットの間だけで [接触座標の第1成分（法線）](https://mujoco.readthedocs.io/en/3.3.7/computation/index.html#contact)を [`mj_contactForce`](https://mujoco.readthedocs.io/en/3.3.7/APIreference/APIfunctions.html) から合算する。熱更新区間では力積を区間長で割る。接触点の個数は実接触面積ではない。
2. **荷重 → 熱流**。片爪ごとの有効面積を `A`、圧縮法線力を `F` として `p = F/A`。圧接中は `h = min(h_max, h_ref (p/p_ref)^n)`、界面抵抗は `R = 1/(h A)` [K/W]。ビレット表面から爪に入る熱流は `Q̇ = (T_surface − T_jaw)/R` [W]。離れると界面の熱流はゼロ。セル中心から表面までの伝導抵抗は界面抵抗に含めない。[圧力に依存する接触熱伝達](https://mooseframework.inl.gov/releases/moose/2024-11-11/source/userobjects/GapFluxModelPressureDependentConduction.html)を簡略化した仮説で、特定鋼種で同定した式ではない。
3. **熱流 → 温度**。幅方向の有限体積列を接触域と周囲に一本ずつ置く。既定では 40 × 100 mm の側面を中央の 20 × 20 mm と残り 3,600 mm² に分け、各列を21セルに分割する。同じ深さの列同士の熱交換（横方向コンダクタンス `k · 4√A · Δx / ℓ`、ℓ = 10 mm）を解いた後、幅方向の伝導と左右独立の爪の熱容量を後退オイラー法で解く。外気への対流（15 W/(m² K)）と放射（放射率 0.75）は、圧接中の有効接触域を除く表面に適用する。接触域の表面温度・中央温度と、全体の平均温度は区別する。側方の伝熱経路は近似で、3次元の温度場は復元していない。
4. **温度 → 幅 → 接触**。初期の高温寸法を基準に、一定の線膨張係数で `w = w₀ [1 + α (T_mean − T₀)]`。この自由収縮幅を左右の接触面の目標位置に戻す。動く接触面は近似で、熱モデルの幅（`width_mm`）・可動面の間隔（`mechanical_face_width_mm`）・爪間距離（`gap_mm`）は同一とは限らない。想定は初期幅から緩やかに縮む場合で、急な幅変更や急停止では一時的な接触の乱れが生じうる。熱応力や摩擦発熱、変形仕事から生じる温度変化は扱っていない。

### 桁と単位の確認

既定の材料値・寸法を用いた手計算であり、実機の測定値ではない。

- 幅 40 mm、α = 14 × 10⁻⁶/K なら、平均温度が 10 K 下がると **5.6 µm** 縮む。表面だけが 10 K 下がってもこの式に直接代入できない。
- 片爪 100 N、有効面積 400 mm² なら、圧力 0.25 MPa、伝熱率約 2,031 W/(m² K)、界面抵抗約 **1.23 K/W**。面積抵抗 `1/h` [m² K/W] とは異なる。パッド外形の投影面積 1,200 mm² をそのまま用いていない。
- 一定荷重で伝熱率の上限に達していなければ、`h A = h_ref (F/p_ref)^n A^(1−n)`。既定の `n = 0.65` では面積を2倍にしても、界面の熱の通りやすさは約1.27倍にしかならない。しかも面積変更は熱を受け渡す領域の分割も変える。温度履歴一本から面積と伝熱率の両方を決め打ちしない。

## 刻みと分割数の確認

公称ケースの30秒時点。MuJoCo 3.3.7、Linux CPU、力学刻み1 ms。桁数は数値比較用で、実機予測の精度ではない。

| 各列のセル数 | 熱更新間隔 | 全体平均 (°C) | 左接触表面 (°C) | 自由収縮 (µm) |
|---:|---:|---:|---:|---:|
| 21 | 10 ms | 892.771 | 658.777 | 60.048 |
| 21 | 5 ms | 892.770 | 658.797 | 60.049 |
| 42 | 10 ms | 892.771 | 659.921 | 60.048 |
| 84 | 5 ms | 892.787 | 660.242 | 60.039 |

既定の結果と最も細かい条件の差は、収縮量では約 0.009 µm だが、接触表面は約 1.47 °C。**平均幅が近くても局所温度が同じとは限らない。** この比較だけでは力学刻み、横方向の近似や接触開始直後の精度は保証できない。

再現手順（リポジトリ直下、依存関係の導入後）：

```sh
python - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
from simulate import run
from thermal import ThermalConfig

with TemporaryDirectory() as tmp:
    for cells, stride in [(21, 10), (21, 5), (42, 10), (84, 5)]:
        cfg = ThermalConfig(cells=cells)
        r = run(30, cfg, Path(tmp), "nominal", stride)
        print(cells, stride, r["mean_c"], r["surface_c"][0], r["mean_shrink_um"])
PY
```

## どこまで変形を解くか

| 手段 | 得意な問い | 別に必要なもの |
|---|---|---|
| 今回の剛体接触＋熱モデル | 冷却の差が把持力に返るか | 接触伝熱率・有効面積・爪剛性の同定 |
| MuJoCo 3.3.7 の [flex](https://mujoco.readthedocs.io/en/3.3.7/modeling.html#deformable-objects) / [elasticity](https://mujoco.readthedocs.io/en/3.3.7/XMLreference.html#flex-elasticity) | 四面体等の変形と接触。標準弾性則は Saint Venant–Kirchhoff | 温度場、熱ひずみの導入、鋼の剛性に対する時間刻み・安定性検証 |
| NVIDIA Newton の [VBD](https://newton-physics.github.io/newton/stable/solvers/vbd.html) | 四面体の変形と剛体との接触を反復計算 | 熱伝導と界面抵抗、温度依存の無応力状態、反復収束の検証 |
| 準静的熱弾性 FEM | 接触域と内部の温度差による反り、弾性応力 | 温度場に対応するメッシュ、支持・接触条件、温度別材料値。塑性や変態は追加モデル |

MuJoCo の [`solver="Newton"`](https://mujoco.readthedocs.io/en/3.3.7/XMLreference.html#option-solver) は拘束を解く方式名で、NVIDIA Newton や [Vertex Block Descent](https://graphics.cs.utah.edu/research/projects/vbd/) とは別物。標準の把持実験は XPBD も VBD も使わない。別の力学ソルバーに替えるだけでは、温度降下も熱収縮も生じない。

Mac では [MuJoCo 3.3.7 の arm64 版](https://pypi.org/project/mujoco/3.3.7/#files)を利用できる。数値計算は `python`、[パッシブビューア](https://mujoco.readthedocs.io/en/3.3.7/python.html#passive-viewer) は `mjpython` を使う。[Newton の macOS 対応](https://newton-physics.github.io/newton/stable/guide/installation.html) も CPU のみで、[Warp](https://nvidia.github.io/warp/stable/user_guide/installation.html) の CUDA 実行を Apple GPU で置き換える前提にはできない。

## 定量評価に進む順序

1. **数値誤差とモデル誤差を分ける。** 同温・断熱なら熱流ゼロ。外気への放熱を切れば、ビレットが失う熱量と左右の爪が得る熱量の合計は等しくなる。熱更新間隔を半減し、さらにセル幅を半減して温度・収縮量・力の差を別々に確認する。特に接触開始時は、非線形な `h` に区間平均力を入れた結果と、各時刻の `h` の平均は一致しない。
2. **接触と放熱を分離して同定する。** 自由冷却で放射率・対流を見積もり、把持時には爪力・爪変位・爪温度・ビレットの表面と内部の温度を同期して比較。酸化膜や粗さの状態をそろえ、同定に使っていない荷重と接触時間で検証する。台座への伝熱や爪の冷却流路が効く実機なら境界条件に加える。
3. **局所変形が必要な場合。** 温度が変わる時間に比べて力学応答が十分速い保持区間なら、[熱ひずみを初期ひずみとして与える準静的解析](https://comet-fenics.readthedocs.io/en/latest/demo/thermoelasticity/thermoelasticity.html)と比較する。まず一様冷却で自由収縮時の応力がほぼゼロ、軸方向を固定した棒では引張応力が生じることを確認。温度依存の α は[接線値と平均値を区別](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEMATRefMap/simamat-c-thermalexpan.htm)する。鋼種・冷却履歴によっては[相変態による潜熱と変態ひずみ](https://doc.comsol.com/6.4/doc/com.comsol.help.metproc/metproc_ug_modeling.3.16.html)が加わる。高温降伏・塑性変形が無視できない場合は、線形熱弾性だけで残留変形を判断しない。
