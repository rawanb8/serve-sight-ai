"""Regenerate authored fixture media. MP4 generation requires an ffmpeg binary."""
from argparse import ArgumentParser
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw

from services.demo_service import BOXES, IMAGE, SCENES, SCHEMATIC_SIZE, STILL, VIDEO


def diagram(statuses):
    image = Image.new("RGB", SCHEMATIC_SIZE, "#eae5d9")
    draw = ImageDraw.Draw(image)
    for y in range(34, 418, 25):
        draw.line((27, y, 741, y), fill="#e2dbcf")
    for x in range(30, 741, 142):
        draw.line((x, 42, x, 402), fill="#e3ddd1")
    draw.rounded_rectangle((18, 18, 749, 400), 12, outline="#afac9f", width=3)
    draw.rounded_rectangle((260, 192, 506, 216), 7, fill="#e0e7dc", outline="#c2cdbf")
    draw.text((384, 204), "SERVICE AISLE", anchor="mm", fill="#466356", font_size=11)
    draw.rectangle((0, 400, 768, 432), fill="#183e35")
    draw.text((22, 416), "TABLESENSE  /  DINING-ROOM SCHEMATIC", anchor="lm", fill="#e5f1ea", font_size=12)
    draw.text((744, 416), "SIMULATION", anchor="rm", fill="#bcdbcb", font_size=11)

    for index, (box, status) in enumerate(zip(BOXES, statuses, strict=True)):
        x, y = (box.x1 + box.x2) // 2, (box.y1 + box.y2) // 2
        for dx in (-31, 31):
            for dy in (-28, 28):
                draw.rounded_rectangle((x + dx - 14, y + dy - 12, x + dx + 14, y + dy + 12), 5,
                                       fill="#5a7a6e", outline="#3d5d50", width=2)
        draw.rounded_rectangle((x-59, y-25, x+59, y+25), 10,
                               fill="#bd8f67", outline="#876548", width=2)
        draw.rounded_rectangle((x-48, y-17, x+48, y+17), 6, outline="#d4a77e", width=1)
        for dx in (-29, 29):
            fill = ("#f6e8c3", "#e9f0e6", "#e3aca0")[status]
            draw.ellipse((x+dx-10, y-10, x+dx+10, y+10), fill=fill, outline="#806b58")
            if status == 2:
                draw.line((x+dx-3, y+3, x+dx+4, y-3), fill="#8f4d36", width=2)
        draw.text((x, y), f"{index + 1:02}", anchor="mm", fill="#35291f", font_size=13)
        if status == 0:
            for dx, dy in ((-31, -32), (31, 32)):
                draw.ellipse((x+dx-9, y+dy-9, x+dx+9, y+dy+9), fill="#e1b45c", outline="#805d33")
    return image


def main():
    parser = ArgumentParser()
    parser.add_argument("--ffmpeg", help="Path to ffmpeg for the H.264 video fixture")
    arguments = parser.parse_args()
    diagram(STILL).save(IMAGE)
    if not arguments.ffmpeg:
        return
    with TemporaryDirectory(prefix="tablesense-fixtures-") as temp:
        directory = Path(temp)
        paths = []
        for index, scene in enumerate(SCENES):
            path = directory / f"scene-{index}.png"
            diagram(scene).save(path)
            paths.extend((f"file '{path.name}'", "duration 5"))
        paths.append(f"file '{path.name}'")
        playlist = directory / "media.txt"
        playlist.write_text("\n".join(paths), encoding="ascii")
        run([arguments.ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "concat",
             "-safe", "0", "-i", playlist.name, "-t", "20", "-vf", "fps=10,tpad=stop_mode=clone:stop_duration=0.2",
             "-c:v", "libx264",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(VIDEO)], check=True, cwd=directory)


if __name__ == "__main__":
    main()
