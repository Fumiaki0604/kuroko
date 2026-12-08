"""動作確認用の仮キャラクター画像（512x640、背景透過）を描く。"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw

W, H, S = 512, 640, 3  # S倍で描いて縮小（アンチエイリアス）

HAIR = (92, 64, 120)
HAIR_D = (66, 44, 90)
SKIN = (255, 228, 212)
SKIN_S = (238, 200, 186)
SHIRT = (88, 128, 200)
WHITE = (255, 255, 255)
IRIS = (70, 120, 205)
PUPIL = (35, 60, 120)
LINE = (60, 38, 52)


def sc(*vals):
    return [v * S for v in vals]


def pts(seq):
    return [(x * S, y * S) for x, y in seq]


def main(out: Path):
    img = Image.new("RGBA", (W * S, H * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    # 後ろ髪
    d.polygon(pts([(118, 220), (394, 220), (424, 525), (88, 525)]), fill=HAIR_D)
    d.ellipse(sc(108, 92, 404, 388), fill=HAIR)
    # 胴体・首
    d.rounded_rectangle(sc(104, 430, 408, 720), radius=80 * S, fill=SHIRT)
    d.rectangle(sc(231, 330, 281, 445), fill=SKIN_S)
    d.polygon(pts([(214, 428), (256, 486), (298, 428)]), fill=WHITE)
    d.polygon(pts([(226, 428), (256, 470), (286, 428)]), fill=SKIN_S)
    # 顔
    d.ellipse(sc(151, 140, 361, 372), fill=SKIN)
    d.polygon(pts([(163, 300), (256, 392), (349, 300)]), fill=SKIN)
    # 横髪（肩にかかる房）
    d.polygon(pts([(150, 210), (182, 230), (184, 400), (170, 505), (128, 520), (138, 400), (126, 300)]), fill=HAIR)
    d.polygon(pts([(362, 210), (330, 230), (328, 400), (342, 505), (384, 520), (374, 400), (386, 300)]), fill=HAIR)
    # 前髪
    d.polygon(pts([(146, 262), (150, 178), (192, 122), (256, 104), (320, 122), (362, 178), (366, 262),
                   (342, 214), (320, 236), (298, 204), (274, 234), (254, 198), (232, 236), (210, 204),
                   (188, 236), (168, 212)]), fill=HAIR)
    # 目
    for cx, cy in [(213, 280), (299, 280)]:
        d.ellipse(sc(cx - 22, cy - 25, cx + 22, cy + 25), fill=WHITE)
        d.ellipse(sc(cx - 16, cy - 19, cx + 16, cy + 24), fill=IRIS)
        d.ellipse(sc(cx - 8, cy - 5, cx + 8, cy + 14), fill=PUPIL)
        d.ellipse(sc(cx - 10, cy - 13, cx - 1, cy - 4), fill=WHITE)
        d.arc(sc(cx - 26, cy - 27, cx + 26, cy + 22), 195, 345, fill=LINE, width=6 * S)
    # 鼻・口
    d.line(sc(256, 306, 258, 312), fill=SKIN_S, width=3 * S)
    d.arc(sc(240, 324, 272, 344), 20, 160, fill=LINE, width=3 * S)
    # 頬
    blush = Image.new("RGBA", img.size, (0, 0, 0, 0))
    bd = ImageDraw.Draw(blush)
    bd.ellipse(sc(186, 308, 224, 320), fill=(255, 140, 150, 110))
    bd.ellipse(sc(288, 308, 326, 320), fill=(255, 140, 150, 110))
    img.alpha_composite(blush)

    out.parent.mkdir(parents=True, exist_ok=True)
    img.resize((W, H), Image.LANCZOS).save(out)
    print(f"saved: {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "projects/sample/sample_chara.png")
