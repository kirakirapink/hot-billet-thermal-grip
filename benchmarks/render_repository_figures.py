"""Generate the diagrams shared by the repository README and offline documentation site."""
from __future__ import annotations

import argparse
from html import escape
from pathlib import Path

W = 1000
BG, PANEL, INK, MUTED, STROKE = "#edf3f8", "#ffffff", "#102c43", "#475f73", "#c6d6e3"
STEEL, ORANGE, WARM, TEAL, FAIL = "#46789a", "#e98039", "#b95026", "#166b60", "#ad414b"
FONT = "'Noto Sans CJK JP','Hiragino Sans','Yu Gothic',sans-serif"


class Figure:
    def __init__(self, h, title, desc):
        self.h = h
        self.items = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {h}" '
            f'width="{W}" height="{h}" role="img" aria-labelledby="title description">',
            f'<title id="title">{escape(title)}</title><desc id="description">{escape(desc)}</desc>',
            '<defs><marker id="arrow" markerWidth="7" markerHeight="7" refX="6" refY="3.5" '
            'orient="auto" markerUnits="strokeWidth"><path d="M0 0 L7 3.5 L0 7 Z" '
            'fill="context-stroke"/></marker>'
            '<marker id="blue" markerWidth="7" markerHeight="7" refX="6" refY="3.5" '
            'orient="auto"><path d="M0 0 L7 3.5 L0 7 Z" fill="#46789a"/></marker>'
            '<marker id="orange" markerWidth="7" markerHeight="7" refX="6" refY="3.5" '
            'orient="auto"><path d="M0 0 L7 3.5 L0 7 Z" fill="#b95026"/></marker>'
            '<marker id="teal" markerWidth="7" markerHeight="7" refX="6" refY="3.5" '
            'orient="auto"><path d="M0 0 L7 3.5 L0 7 Z" fill="#166b60"/></marker></defs>',
        ]
        self.rect(0, 0, W, h, BG, radius=20)

    def rect(self, x, y, w, h, fill=PANEL, stroke=None, radius=0):
        color = '' if stroke is None else f' stroke="{stroke}" stroke-width="1.5"'
        self.items.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{fill}"{color}/>')

    def text(self, x, y, content, size=21, color=INK, weight=500, anchor="start"):
        self.items.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" '
                          f'font-family="{FONT}" font-size="{size}" font-weight="{weight}">{escape(content)}</text>')

    def path(self, pointer, color=STEEL, sw=3, arrow=None, dashes=None):
        attrs = ''
        if arrow:
            attrs += f' marker-end="url(#{arrow})"'
        if dashes:
            attrs += f' stroke-dasharray="{dashes}"'
        self.items.append(f'<path d="{pointer}" fill="none" stroke="{color}" stroke-width="{sw}" '
                          f'stroke-linecap="round" stroke-linejoin="round"{attrs}/>')

    def circle(self, x, y, radius, fill, stroke=None, dash=False):
        opts = '' if stroke is None else f' stroke="{stroke}" stroke-width="2"'
        if dash:
            opts += ' stroke-dasharray="5 4"'
        self.items.append(f'<circle cx="{x}" cy="{y}" r="{radius}" fill="{fill}"{opts}/>')

    def title(self, tag, title, desc):
        self.text(31, 42, tag, 17, TEAL, 750)
        self.text(30, 83, title, 34, INK, 760)
        self.text(31, 117, desc, 19, MUTED)

    def save(self, out, name):
        (out / (name + ".svg")).write_text("\n".join(self.items + ["</svg>"])+"\n", encoding="utf-8")


def purpose(out):
    f = Figure(457, "目的｜冷却で変わる把持",
               "円柱を掴んでから冷えた時、径・反力・摩擦支持がどう変わるかを追う。縮みと隙間は模式的な強調。")
    f.title("01 / PURPOSE", "冷えたから落ちるのか、最初から掴めないのか",
            "アルミ円柱 φ40 × 100 mm ｜ 標準例：ビレット・爪 500 ℃、周囲 25 ℃")
    titles = [("掴む", "法線力で支える"), ("冷える", "空気・爪に熱が移る"),
              ("径が縮む", "爪の位置が同じでも"), ("滑り・落下", "摩擦で支えきれない")]
    for i, (title, cap) in enumerate(titles):
        x = 30+i*241
        cx = x+106
        y = 246
        f.rect(x, 145, 212, 225, PANEL, STROKE, 13)
        f.text(x+15, 177, "0"+str(i+1), 15, TEAL, 760)
        f.text(cx, 319, title, 26, INK, 760, "middle")
        f.text(cx, 346, cap, 15, MUTED, 550, "middle")
        left = cx-55
        right = cx+40
        f.rect(left, y-39, 15, 78, STEEL, radius=3)
        f.rect(right, y-39, 15, 78, STEEL, radius=3)
        if i == 0:
            f.circle(cx,y,39,ORANGE,WARM)
            f.path(f"M{x+12} {y} H{left-4}",STEEL,3,"blue")
            f.path(f"M{x+199} {y} H{right+20}",STEEL,3,"blue")
        elif i == 1:
            f.circle(cx,y,38,ORANGE,WARM)
            for dx in (-23,0,23):
                f.path(f"M{cx+dx} {y-41} q 8 -7 0 -15 q -8 -6 0 -14",WARM,2.5,"orange")
        elif i == 2:
            f.circle(cx,y,39,"none",MUTED,True)
            f.circle(cx,y,32,ORANGE,WARM)
            f.path(f"M{cx-36} {y+48} H{cx+36}",STEEL,2)
            f.text(cx, 362, "縮み・すき間は強調", 12, MUTED, 540, "middle")
        else:
            f.circle(cx,y,38,"none",STROKE,True)
            f.circle(cx,y+20,31,ORANGE,WARM)
            f.path(f"M{x+177} {y-22} V{y+45}",WARM,3,"orange")
        if i < 3:
            f.path(f"M{x+219} {y} H{x+234}",TEAL,2.2,"teal")
    f.rect(30, 390, 937, 44, "#deeee9", radius=9)
    f.text(48, 418, "閉ループ　接触荷重 → 伝熱 → 温度・収縮 → 衝突径・変形 → 次の接触荷重",20,TEAL,730)
    f.save(out,"purpose")


def validation(out):
    f = Figure(466, "検証｜数値試験から運動・速度へ",
               "自由収縮、固定爪での接触、動的保持、速度を別々に判定する。対照は径固定・熱収縮・途中の増し締め。")
    f.title("02 / VALIDATION", "収縮・接触・運動・速度は別々に確かめる",
            "前段を通してから次へ。たとえば固定径で持ち上がらない試験は、熱による落下の判定に使わない。")
    stages = [("自由収縮", "寸法が縮むか", "10 K 冷却 → 約12 µm"),
              ("固定爪", "接触が消えるか", "39.995 mmの隙間"),
              ("搬送・保持", "対照で挙動が変わるか", "保持 → 滑り → 着地"),
              ("実行時間", "操作に間に合うか", "20 ms周期・p95")]
    for i,(label,cap,note) in enumerate(stages):
        x=30+i*241
        f.rect(x,148,212,190,PANEL,STROKE,13)
        f.text(x+17,178,f"0{i+1}",16,TEAL,740)
        cx=x+105
        yc=222
        if i==0:
            f.circle(cx,yc,30,"none",MUTED,True)
            f.circle(cx,yc,23,ORANGE,WARM)
            f.path(f"M{cx-29} {yc+37} H{cx+29}",STEEL,2)
            for v in (-29,29):
                f.path(f"M{cx+v} {yc+30} v 12",STEEL,2)
        elif i==1:
            f.rect(cx-43,yc-25,12,50,STEEL,radius=3)
            f.rect(cx+31,yc-25,12,50,STEEL,radius=3)
            f.circle(cx,yc,26,ORANGE,WARM)
            f.path(f"M{cx-29} {yc-34} H{cx+29}",STEEL,2)
        elif i==2:
            f.rect(cx-46,yc-31,13,57,STEEL,radius=3)
            f.rect(cx+33,yc-31,13,57,STEEL,radius=3)
            f.circle(cx,yc-3,31,"none",STROKE,True)
            f.circle(cx,yc+18,23,ORANGE,WARM)
            f.path(f"M{cx+54} {yc-17} v 42",WARM,3,"orange")
        else:
            f.circle(cx,yc,30,"none",STEEL)
            f.path(f"M{cx} {yc-18} V{yc} l 12 8",TEAL,3)
            f.circle(cx,yc,3,TEAL)
        f.text(x+16,286,label,24,INK,740)
        f.text(x+16,311,cap,15,MUTED,580)
        f.text(x+16,328,note,13,TEAL,680)
        if i<3:
            f.path(f"M{x+219} 236 H{x+234}",TEAL,2.2,"teal")
    f.text(32, 378, "動的試験の対照：同じ動作で、変える条件を絞る", 20, INK, 730)
    for i,(title,bg,col) in enumerate([("A  固定径","#e4edf6",STEEL),("B  熱収縮あり","#fceadd",WARM),("C  収縮＋締め増し","#deeee9",TEAL)]):
        x=30+i*316
        f.rect(x, 399, 305, 43, bg, radius=9)
        f.text(x+18, 426, title, 19, col, 720)
    f.save(out,"validation")


def reading_map(out):
    f = Figure(387, "資料マップ｜目的から再現、移植へ",
               "レポートは docs、比較映像は media、元の計測は results、再実行するコードは benchmarks、入力形状は assets。")
    f.title("03 / REPOSITORY MAP", "知りたいことから資料を選ぶ",
            "読む順に固定しない。根拠・再現・次の判断へ、それぞれの入口から移動できる。")
    items = [
        ("01", "まず結果", "README", "判定と同期映像"),
        ("02", "方法と根拠", "docs/ · results/", "検証条件・値・限界"),
        ("03", "同じ試験を再現", "benchmarks/ · assets/", "実行コード・入力モデル"),
        ("04", "Isaac Simへ移植", "docs/isaac-sim-6.2.md", "次の試験と合格条件"),
    ]
    for i,(ix,title,loc,cap) in enumerate(items):
        x=30+i*241
        f.rect(x,145,212,169,PANEL,STROKE,13)
        f.rect(x+14,162,38,30,"#deeee9",radius=6)
        f.text(x+33,183,ix,16,TEAL,750,"middle")
        f.text(x+15,225,title,21,INK,760)
        f.text(x+15,253,loc,14,TEAL,650)
        f.text(x+15,285,cap,14,MUTED)
        if i<3:
            f.path(f"M{x+219} 226 H{x+234}",TEAL,2.2,"teal")
    f.text(31,354,"media/ ＝ 見るための映像  •  results/ ＝ 根拠となる計測  •  site/ ＝ クローンで開く閲覧用ページ",17,MUTED,600)
    f.save(out,"reading-map")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("media/site"))
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    for make in (purpose, validation, reading_map):
        make(a.out)
