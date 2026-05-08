import json
import os
import re
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bubble_typeset_engine import score_and_refine, LayoutConfig

# ====================== 配置区 ======================
INPUT_IMAGE_DIR = "clean_img"  # 已经擦字后的图片目录
INPUT_JSON_DIR = "json_out"    # 翻译结果 JSON 目录
OUTPUT_DIR = "output"          # 输出最终渲染图

# 渲染字号控制
BASE_FONT_SIZE = 22
MAX_FONT_SIZE = 28
MIN_FONT_SIZE = 8
PADDING_RATIO = 0.15  # bbox 内部安全边距
# ==================================================

# 字体配置，可以按需调整为 Noto CJK 或系统中文字体
FONT_PATHS = [
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",  # 文泉驿微米黑
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",    # 文泉驿正黑
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSerifCJK-Regular.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]

os.makedirs(OUTPUT_DIR, exist_ok=True)


def find_font():
    """查找支持中文的字体，优先 WenQuanYi 和 Noto Sans CJK"""
    # 首先检查预定义路径
    for path in FONT_PATHS:
        if os.path.exists(path):
            if test_font_rendering(path):
                print(f"✓ 找到可用字体: {path}")
                return path

    # 如果都没有找到，尝试系统字体目录，优先搜索 WenQuanYi 和 Noto
    system_font_dirs = [
        "/usr/share/fonts",
        "/usr/local/share/fonts",
        "/System/Library/Fonts",  # macOS
        "/Library/Fonts",  # macOS
        "C:\\Windows\\Fonts",  # Windows
    ]

    # 优先级：文泉驿 > Noto CJK > 其他中文字体
    priority_keywords = [
        'wqy', 'wenquanyi', '文泉驿',  # 文泉驿系列
        'noto.*cjk', 'notosanscjk',  # Noto Sans CJK
        'cjk', 'chinese', 'zh', 'cn'  # 其他中文字体
    ]

    found_fonts = []

    for font_dir in system_font_dirs:
        if os.path.exists(font_dir):
            for root, dirs, files in os.walk(font_dir):
                for file in files:
                    if file.lower().endswith(('.ttf', '.ttc', '.otf')):
                        font_path = os.path.join(root, file)
                        file_lower = file.lower()

                        # 计算优先级
                        priority = 0
                        for i, keyword in enumerate(priority_keywords):
                            if keyword in file_lower:
                                priority = len(priority_keywords) - i
                                break

                        found_fonts.append((priority, font_path))

    # 按优先级排序
    found_fonts.sort(reverse=True, key=lambda x: x[0])

    # 测试字体
    for priority, font_path in found_fonts:
        if test_font_rendering(font_path):
            print(f"✓ 找到可用字体 (优先级{priority}): {font_path}")
            return font_path

    return None


def load_font(font_path, size):
    """加载字体：优先 Noto Sans CJK SC，其次 Source Han Sans，失败则显式报错"""
    candidates = [
        font_path,
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf",
        "/usr/share/fonts/truetype/noto/NotoSansCJKsc-Regular.otf",
        "/usr/share/fonts/opentype/source-han-sans/SourceHanSansSC-Regular.otf",
        "/usr/share/fonts/truetype/source-han-sans/SourceHanSansSC-Regular.otf",
    ]
    tried = []
    for path in candidates:
        if not path:
            continue
        tried.append(path)
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size, encoding="utf-8")
            except (OSError, IOError, TypeError):
                continue
    raise RuntimeError(
        "未找到可用中文字体（Noto Sans CJK SC / Source Han Sans SC）。"
        f"已尝试: {tried}"
    )


def test_font_rendering(font_path):
    """测试字体是否能正确渲染中文"""
    try:
        font = load_font(font_path, 20)
        img = Image.new('RGB', (200, 50), color='white')
        draw = ImageDraw.Draw(img)
        draw.text((10, 10), '测试中文 Hello', font=font, fill='black')

        # 检查是否有非白色像素（表示成功渲染）
        pixels = list(img.getdata())
        non_white_pixels = [p for p in pixels if p != (255, 255, 255)]
        return len(non_white_pixels) > 0
    except Exception as e:
        print(f"字体测试失败: {e}")
        return False


def measure_text(text, font, draw):
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def round_even(size):
    return int(size // 2 * 2) if size % 2 == 0 else int((size // 2) * 2 + 2)


def draw_centered_text(draw, bbox, lines, font, fill=(0, 0, 0), line_spacing=2):
    x, y, w, h = bbox
    line_sizes = [measure_text(line, font, draw) for line in lines]
    total_height = sum(height for _, height in line_sizes) + max(0, len(lines) - 1) * line_spacing
    start_y = y + max((h - total_height) // 2, 0)

    for line, (line_width, line_height) in zip(lines, line_sizes):
        text_x = x + max((w - line_width) // 2, 0)
        draw.text((text_x, start_y), line, font=font, fill=fill)
        start_y += line_height + line_spacing


def render_image_with_json(image_path, json_path, output_path, font_path):
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)

    with open(json_path, "r", encoding="utf-8") as f:
        bubbles = json.load(f)

    def _decode_mask(mask_obj, w, h):
        if mask_obj is None:
            return None
        # 支持 mask 路径
        if isinstance(mask_obj, str):
            if os.path.exists(mask_obj):
                m = cv2.imread(mask_obj, cv2.IMREAD_GRAYSCALE)
                if m is None:
                    return None
                return (m > 0).astype(np.uint8) * 255
            return None
        # 支持二维数组
        if isinstance(mask_obj, list):
            try:
                arr = np.array(mask_obj, dtype=np.uint8)
                if arr.ndim == 2:
                    if arr.shape != (h, w):
                        arr = cv2.resize(arr, (w, h), interpolation=cv2.INTER_NEAREST)
                    return (arr > 0).astype(np.uint8) * 255
            except Exception:
                return None
        return None

    for item in bubbles:
        text = item.get("translated", "").strip()
        if not text:
            text = item.get("original", "").strip()
        if not text:
            continue
        bbox = item.get("bbox")
        if not bbox or len(bbox) != 4:
            continue

        x, y, w, h = bbox

        # 使用新的气泡排版引擎进行自动多次尝试与评分
        config = LayoutConfig(
            target_min_chars=6,
            target_max_chars=12,
            target_fill_min=0.60,
            target_fill_max=0.85,
            padding_ratio=PADDING_RATIO,
            base_font_size=BASE_FONT_SIZE,
            min_font_size=MIN_FONT_SIZE,
            max_font_size=MAX_FONT_SIZE,
            line_spacing=2,
            max_attempts=5,
        )

        result = score_and_refine(
            text=text,
            bubble_box=(x, y, w, h),
            draw=draw,
            font_path=font_path,
            bubble_shape={
                "bbox": (x, y, w, h),
                "polygon": item.get("polygon"),
                "mask": _decode_mask(item.get("mask"), w, h),
            },
            config=config,
        )

        lines = [line for line in result.lines if line.strip()]
        font = result.font

        lines = [line for line in lines if line.strip()]
        if not lines:
            # 如果无法适应，尝试用最小字体强制放省略号
            font = load_font(font_path, MIN_FONT_SIZE)
            lines = ["..."]
            print(f"⚠️ 文字过长，强制放省略号: {text[:20]}... at {bbox}")

        draw_centered_text(draw, (x, y, w, h), lines, font)
        print(f"写入: {text[:25]}... → {len(lines)}行, 字号 {font.size} at {bbox}")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    image.save(output_path)
    print(f"✅ 已保存: {output_path}")


def normalize_output_filename(filename):
    name, ext = os.path.splitext(filename)
    m = re.match(r'^(.*?)(\d+)$', name)
    if m:
        return f"{m.group(1)}_hanhua{m.group(2)}{ext}"
    return f"{name}_hanhua{ext}"


def find_json_path_for_image(image_name, input_json_dir, image_rel_dir=""):
    """根据图片文件名中的页码匹配 JSON 文件名，先按相对目录查找，再全局模糊匹配"""
    page_numbers = re.findall(r"(\d+)", image_name)
    candidates = []

    if page_numbers:
        page_id = page_numbers[-1]  # 取最后一个数字，通常是页码
        candidates.extend([
            f"page_{page_id}.json",
            f"page_{page_id.zfill(3)}.json",
            f"page_{str(int(page_id)).zfill(3)}.json",
        ])

    base_name = os.path.splitext(image_name)[0]
    candidates.append(f"{base_name}.json")

    search_dirs = [input_json_dir]
    if image_rel_dir:
        search_dirs.append(os.path.join(input_json_dir, image_rel_dir))  # 子目录后搜索

    for search_dir in search_dirs:
        for candidate in candidates:
            candidate_path = os.path.join(search_dir, candidate)
            if os.path.exists(candidate_path):
                return candidate_path

    # 如果没有找到精确匹配，返回 None
    return None


def test_font_before_start(font_path):
    """在开始渲染前测试字体是否能正确渲染中文"""
    if not font_path:
        print("❌ 未找到字体文件")
        return False

    try:
        font = load_font(font_path, 20)
        img = Image.new('RGB', (100, 50), color='white')
        draw = ImageDraw.Draw(img)
        draw.text((5, 5), '测试中文', font=font, fill='black')

        # 保存测试图片
        test_path = os.path.join(OUTPUT_DIR, 'font_test.png')
        img.save(test_path)
        print(f"✓ 字体测试图片已保存: {test_path}")

        # 检查是否有非白色像素（表示成功渲染）
        pixels = list(img.getdata())
        non_white_pixels = [p for p in pixels if p != (255, 255, 255)]

        if len(non_white_pixels) < 10:  # 如果非白色像素太少，说明渲染失败
            print("❌ 字体渲染测试失败：未检测到有效字符渲染")
            print("   可能是字体不支持中文，或编码问题")
            return False

        print("✓ 字体渲染测试通过")
        return True

    except Exception as e:
        print(f"❌ 字体测试失败: {e}")
        return False


def main():
    font_path = find_font()
    if not font_path:
        print("❌ 未找到支持中文的字体，请安装 Noto Sans CJK SC 或 Source Han Sans SC")
        return

    # 在开始渲染前测试字体
    if not test_font_before_start(font_path):
        print("❌ 字体测试失败，停止执行。请检查字体安装或路径。")
        return

    print(f"✓ 使用字体: {font_path}")

    image_files = []
    for dirpath, _, filenames in os.walk(INPUT_IMAGE_DIR):
        for name in filenames:
            if name.lower().endswith((".jpg", ".jpeg", ".png")):
                abs_path = os.path.join(dirpath, name)
                rel_path = os.path.relpath(abs_path, INPUT_IMAGE_DIR)
                image_files.append((abs_path, rel_path))

    image_files = sorted(image_files, key=lambda x: x[1])
    if not image_files:
        print("❌ 没有找到输入图片")
        return

    json_files = []
    for dirpath, _, filenames in os.walk(INPUT_JSON_DIR):
        for name in filenames:
            if name.lower().endswith('.json'):
                json_files.append(os.path.join(dirpath, name))
    json_files = sorted(json_files)

    for idx, (abs_path, rel_path) in enumerate(image_files):
        output_rel_dir = os.path.dirname(rel_path)
        base_name = os.path.basename(rel_path)
        output_name = normalize_output_filename(base_name)
        output_path = os.path.join(OUTPUT_DIR, output_rel_dir, output_name)

        image_rel_dir = os.path.dirname(rel_path)
        json_path = find_json_path_for_image(base_name, INPUT_JSON_DIR, image_rel_dir)
        if not json_path and len(json_files) == len(image_files):
            json_path = json_files[idx]
            print(f"⚠️ 使用顺序匹配 JSON: {os.path.basename(json_path)}")

        if not json_path:
            print(f"⚠️ 跳过 {rel_path}：未找到匹配的 JSON")
            continue

        print(f"\n🎨 渲染: {rel_path} / {os.path.basename(json_path)}")
        render_image_with_json(abs_path, json_path, output_path, font_path)


if __name__ == "__main__":
    main()
