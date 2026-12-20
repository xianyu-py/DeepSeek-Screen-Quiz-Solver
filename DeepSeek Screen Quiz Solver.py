import os
import pyautogui# 屏幕截图与鼠标控制
from PIL import Image
import cv2  # 图像通道转换，供 PaddleOCR 使用
from openai import OpenAI# AI API 调用
from pynput import keyboard# 键盘监听与线程
from paddleocr import PaddleOCR# OCR 识别（替代 pytesseract）
import threading
import time
import io
import base64
import re
import numpy as np

pyautogui.PAUSE = 0.2  # 每次 pyautogui 动作后自动停顿 0.2 秒，让操作更稳

# 规避 PaddlePaddle 3.3.x 在 Windows CPU 上 PIR + oneDNN 的已知兼容 bug（必须在导入 paddleocr 之前设置）
os.environ.setdefault("FLAGS_enable_pir_api", "0")

# ================= 控制台输入串行化（多线程安全） =================
# 主线程提示与 Q 键确认线程可能同时 input()，行输入会被不确定地抢走；
# 用锁保证同一时刻只有一个提示在读输入，并记录"是否有提示挂起"。

_console_lock = threading.Lock()
_prompt_lock = threading.Lock()
_prompt_count = 0


def console_input(text=""):
    global _prompt_count
    with _prompt_lock:
        _prompt_count += 1
    try:
        with _console_lock:
            return input(text)
    finally:
        with _prompt_lock:
            _prompt_count -= 1


def prompt_busy():
    """当前是否有提示正在等待控制台输入"""
    with _prompt_lock:
        return _prompt_count > 0

# ================= 预先写好的提示词（原样发给模型） =================
PROMPT = """当接收到图片信息后，识别并解答图中的一道单选题，允许联网搜索。
得到答案后，你必须且只需从 A、B、C、D 四个选项中返回一个作为返回值，且只需要返回这四个大写字母，不需要做出任何解释，不要做任何提示的提问。
对于存疑的答案，也只需选出你认为最正确的选项，不要多选。
若在图中识别到“答题完成”“恭喜通关”“考试完毕”等带有明显“答题已结束”的提示字样，则返回 "finished"。
如果图片中既没有题目文字，也没有选项内容，也视为答题结束，返回 "finished"。如果以上情况均未在图片中识别出，则返回 "error" 并停止作答。
综上，你的返回值有且仅有 "A"、"B"、"C"、"D"、"error"、"finished" 六个，不要在返回以上六个值之后做出任何解释或提问，
也不要作“我是 AI，我是一个大语言模型”等在你任务范围外的任何回应。"""

client = None      # 在 acquire() 中初始化
ocr_engine = None  # 在 init_ocr() 中初始化

# ================= 第一步：API 密钥 + 模式选择（acquire） =================


def acquire():
    """获取 API 密钥并选择工作模式，返回 pattern（True = 调用鼠标答题）"""
    global client
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        api_key = console_input("请输入你的 DeepSeek API 密钥：").strip()
    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

    while True:
        mode = console_input(
            "请选择工作模式：\n"
            "  1 = 自动点击模式（识别答案后自动移动鼠标并点击）\n"
            "  2 = 仅识别模式（只在控制台显示答案，不移动鼠标，适合调试）\n"
            "输入 1 或 2："
        ).strip()
        if mode == "1":
            print("已选择：自动点击模式")
            return True
        if mode == "2":
            print("已选择：仅识别模式")
            return False
        print("输入无效，请重新输入。")


def clean_answer(raw):
    """返回值清洗层：content 只认 A/B/C/D/finished/error，其余一律归为 error"""
    if not raw:
        return "error"
    text = raw.strip().strip('"').strip("'").strip("。.").strip()

    if text.lower().startswith("finished"):
        return "finished"
    if text.lower().startswith("error"):
        return "error"

    for ch in text:
        if "A" <= ch <= "Z":
            return ch if ch in ("A", "B", "C", "D") else "error"
    return "error"


def ask_ai(screenshot: Image.Image) -> str:
    """把截图发给 deepseek-flash，返回清洗后的 6 个值之一；API 失败时交互式修复后重试"""
    global client
    buffer = io.BytesIO()
    screenshot.save(buffer, format="PNG")
    image_url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("utf-8")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_url}},
                {"type": "text", "text": PROMPT},
            ],
        }
    ]

    while True:
        try:
            response = client.chat.completions.create(
                model="deepseek-flash",
                messages=messages,
                extra_body={"thinking": {"type": "disabled"}},  # 关闭思考模式
            )
            content = response.choices[0].message.content
            print(f"[AI 原始返回] {content!r}")
            return clean_answer(content)
        except Exception as error:
            print(f"[AI 调用失败] {type(error).__name__}: {error}")
            if "Authentication" in type(error).__name__:
                print("  密钥无效或已被拒绝，需要重新输入正确的 API 密钥。")
            elif "APIConnection" in type(error).__name__:
                print("  通常是网络/代理问题，也可能是密钥错误，建议先重输密钥再试。")
            choice = console_input(
                "如何处理？\n"
                "  1 = 重新输入 API 密钥并重试\n"
                "  2 = 不换密钥，直接重试\n"
                "  3 = 放弃本题（返回 error，继续答题）\n"
                "请选择（1/2/3）："
            ).strip()
            if choice == "3":
                return "error"
            if choice == "1":
                while True:
                    new_key = console_input("请输入正确的 DeepSeek API 密钥（一般以 sk- 开头）：").strip()
                    if new_key:
                        break
                    print("密钥不能为空，请重新输入。")
                if not new_key.startswith("sk-"):
                    print("[提示] 该密钥不以 sk- 开头，请确认没有输错。")
                client = OpenAI(api_key=new_key, base_url="https://api.deepseek.com")
                print("API 客户端已更新，正在重试…")
            else:
                print("正在重试…")

# ================= PaddleOCR 封装 =================


def init_ocr():
    """初始化 PaddleOCR：优先轻量 mobile 模型，失败自动回退默认模型"""
    global ocr_engine
    print("正在加载 PaddleOCR 模型（首次运行需要下载模型，请耐心等待）…")
    try:
        ocr_engine = PaddleOCR(
            lang="ch",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            enable_mkldnn=False,  # 关闭 oneDNN 加速，规避 3.3.x 的 PIR 属性转换 bug
            text_detection_model_name="PP-OCRv5_mobile_det",      # 轻量检测模型，速度快数倍
            text_recognition_model_name="PP-OCRv5_mobile_rec",    # 轻量识别模型
        )
        print("PaddleOCR 加载完成（轻量 mobile 模型）。")
        return
    except Exception as error:
        print(f"[!] 轻量模型加载失败（{type(error).__name__}: {error}），改用默认模型重试…")
    try:
        ocr_engine = PaddleOCR(
            lang="ch",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            enable_mkldnn=False,
        )
    except TypeError:
        ocr_engine = PaddleOCR(lang="ch", use_angle_cls=False, enable_mkldnn=False)
    print("PaddleOCR 加载完成。")


def box_to_line(text, poly):
    poly = np.array(poly)
    x = int(poly[:, 0].min())
    y = int(poly[:, 1].min())
    w = int(poly[:, 0].max()) - x
    h = int(poly[:, 1].max()) - y
    return str(text), (x, y, w, h)


def ocr_lines(image_bgr):
    """统一返回 [(text, (x, y, w, h)), ...]，坐标为图像内像素坐标"""
    lines = []
    if hasattr(ocr_engine, "predict"):  # PaddleOCR 3.x
        for result in ocr_engine.predict(image_bgr):
            for text, poly in zip(result["rec_texts"], result["rec_polys"]):
                lines.append(box_to_line(text, poly))
    else:  # PaddleOCR 2.x 兼容
        pages = ocr_engine.ocr(image_bgr, cls=False)
        for page in pages:
            for line in page or []:
                box, (text, _score) = line
                lines.append(box_to_line(text, box))
    return lines


def screenshot_bgr(region, scale=1):
    screenshot = pyautogui.screenshot(region=region)
    image = cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGB2BGR)
    if scale != 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return image


LABEL_MAP = {
    "A": "A", "a": "A", "Ａ": "A", "ａ": "A",
    "B": "B", "b": "B", "Ｂ": "B", "ｂ": "B",
    "C": "C", "c": "C", "Ｃ": "C", "ｃ": "C",
    "D": "D", "d": "D", "Ｄ": "D", "ｄ": "D",
}


def label_of(text):
    """取一行文本开头的选项字母（容错全角/小写/括号），不是 A~D 返回 None"""
    clean = text.strip().lstrip("([【（ \u3000")
    if not clean:
        return None
    return LABEL_MAP.get(clean[0])


def complete_points(points):
    """已识别到至少两个字母时，按选项竖直等间距的规律线性推算缺失字母坐标"""
    orders = "ABCD"
    known = sorted((orders.index(k), v) for k, v in points.items())
    if len(known) < 2:
        return points
    (i1, (x1, y1)), (i2, (x2, y2)) = known[0], known[-1]
    if i1 == i2:
        return points
    for index, label in enumerate(orders):
        if label in points:
            continue
        ratio = (index - i1) / (i2 - i1)
        points[label] = (
            int(round(x1 + (x2 - x1) * ratio)),
            int(round(y1 + (y2 - y1) * ratio)),
        )
    return points

# ================= 第二步：坐标采集 + screen-1 / screen-2 =================


def countdown(seconds: int, message: str):
    for second in range(seconds, 0, -1):
        print(f"  {message}{second} 秒…", end="\r", flush=True)
        time.sleep(1)
    print()


def pick_region(name: str):
    """框选区域：左上角、右下角各按一次回车，各带 1 秒倒计时"""
    print(f"\n===== 框选【{name}】=====")
    console_input(f" 把鼠标移到【{name}】的左上角，按回车")
    countdown(1, "请勿移动鼠标，")
    x1, y1 = pyautogui.position()
    console_input(f" 把鼠标移到【{name}】的右下角，按回车")
    countdown(1, "请勿移动鼠标，")
    x2, y2 = pyautogui.position()
    region = (min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1))
    print(f" ✓ 已记录【{name}】：left={region[0]}, top={region[1]}, width={region[2]}, height={region[3]}")
    return region


ITEM_PROMPT = "题号区域（请把整个题号框进来，例如 14/100 的完整内容，程序会自动只取斜杠左边的数字）"
QUESTION_PROMPT = "题目范围"
OPTION_PROMPT = "选项区域（把 A、B、C、D 四个选项一起框进来，不用逐个录坐标）"


def select_all_regions(pattern):
    regions = {}
    regions["item"] = pick_region(ITEM_PROMPT)
    regions["question"] = pick_region(QUESTION_PROMPT)
    if pattern:
        regions["options"] = pick_region(OPTION_PROMPT)
    else:
        regions["options"] = None
        print("\n（仅识别模式不需要选项区域，已跳过框选）")
    return regions


def ask_confirm(prompt):
    while True:
        answer = console_input(prompt).strip().lower()
        if answer == "y":
            return True
        else:
            print("就绪了就输入 Y/y 哦 ")
            return False


def reconfigure_regions(regions, pattern):
    """error 后允许用户单独重新框选任意区域，不必重启程序"""
    print("\n===== 重新调整区域 =====")
    if ask_confirm("是否重新框选题号区域？（Y/y 或 N/n）"):
        regions["item"] = pick_region(ITEM_PROMPT)
    if ask_confirm("是否重新框选题目范围？（Y/y 或 N/n）"):
        regions["question"] = pick_region(QUESTION_PROMPT)
    if pattern and ask_confirm("是否重新框选选项区域？（Y/y 或 N/n）"):
        regions["options"] = pick_region(OPTION_PROMPT)
    print("区域调整完成。")
    return regions


def screen1(item_region, verbose=True):
    """事件 screen-1：识别题号，支持 '24/100' 形式，只取斜杠左边"""
    lines = ocr_lines(screenshot_bgr(item_region))
    raw_text = " | ".join(text for text, _ in lines)

    number = None
    for text, _ in lines:  # 优先匹配 "24/100" 这类带斜杠的题号
        match = re.search(r"(\d+)\s*/\s*\d+", text)
        if match:
            number = int(match.group(1))
            break
    if number is None:     # 只识别到单个数字，就认为它是题号
        for text, _ in lines:
            match = re.search(r"\d+", text)
            if match:
                number = int(match.group(0))
                break

    if verbose:
        print(f"[screen-1] OCR 原文：{raw_text!r}，题号：{number}")
    return raw_text, number


def screen2(question_region):
    """事件 screen-2：题目区域截图 → 交给 AI 分析"""
    screenshot = pyautogui.screenshot(region=question_region)
    return ask_ai(screenshot)


def locate_option_points(option_region, image_bgr=None):
    """多级定位 A~D 的实际屏幕坐标，返回 (points, 定位方式)；完全失败返回 (None, None)"""
    scale = 2  # 放大 2 倍再识别，小号字母检出率明显更高
    if image_bgr is None:
        image_bgr = screenshot_bgr(option_region, scale)
    raw_lines = ocr_lines(image_bgr)
    lines = [
        (text, (x // scale, y // scale, w // scale, h // scale))
        for text, (x, y, w, h) in raw_lines
    ]

    if not lines:
        print("[调试] 选项区域没有识别到任何文字，请检查截图是否正确")
        save_debug_image(option_region)
        return None, None

    # 第 1 级：行首字母匹配（容错全角、小写、括号）
    points = {}
    for text, (x, y, w, h) in lines:
        label = label_of(text)
        if label and label not in points:
            points[label] = (option_region[0] + x + w // 2, option_region[1] + y + h // 2)
    if len(points) == 4:
        return points, "字母识别"

    # 第 2 级：只识别到部分字母时，按等间距线性推算其余字母
    if len(points) >= 2:
        points = complete_points(points)
        if len(points) == 4:
            return points, "字母识别 + 插值补齐"

    # 第 3 级：认不出字母时用文本行——选项永远在区域文字的最下方，取最后 4 行
    if len(lines) >= 4:
        rows = sorted(lines, key=lambda item: item[1][1])
        points = {}
        for label, (_, (x, y, w, h)) in zip("ABCD", rows[-4:]):
            points[label] = (option_region[0] + x + w // 2, option_region[1] + y + h // 2)
        print(f"[调试] 未匹配到选项字母，按最下方 4 行文本定位。识别内容：{[t for t, _ in lines]}")
        return points, "文本行定位"

    print(f"[调试] 选项区域识别内容不足 4 行：{[t for t, _ in lines]}")
    save_debug_image(option_region)
    return None, None


def save_debug_image(option_region):
    """定位失败时保存截图，便于排查框选位置或与屏幕缩放有关的坐标问题"""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "debug_options.png")
    cv2.imwrite(path, screenshot_bgr(option_region))
    print(f"[调试] 已保存选项区域截图：{path}")


def grid_option_points(option_region):
    """最终兜底：把选项区域竖直四等分，取每份中心作为 A~D"""
    left, top, width, height = option_region
    points = {}
    for index, label in enumerate(("A", "B", "C", "D")):
        points[label] = (left + width // 2, top + height * (2 * index + 1) // 8)
    return points


option_cache = None         # 预定位结果 (points, source)
option_cache_thread = None  # 预定位后台线程


def _option_prefetch_worker(option_region, image_bgr):
    global option_cache
    option_cache = locate_option_points(option_region, image_bgr)


def start_option_prefetch(option_region):
    """在向 AI 发送题目截图的同一时刻，后台线程先定位好选项坐标"""
    global option_cache, option_cache_thread
    option_cache = None
    image = screenshot_bgr(option_region, 2)  # 截图在主线程快速完成，线程只跑 OCR
    option_cache_thread = threading.Thread(
        target=_option_prefetch_worker, args=(option_region, image), daemon=True
    )
    option_cache_thread.start()


def take_option_points(option_region):
    """取预定位结果（每份只用一次，避免串到下一题）；没有可用结果就现场定位"""
    global option_cache, option_cache_thread
    thread = option_cache_thread
    option_cache_thread = None
    if thread is not None:
        thread.join()
    result = option_cache
    option_cache = None
    if result is not None:
        return result
    return locate_option_points(option_region)


def click_option(label, option_region):
    points, source = take_option_points(option_region)
    if points is None:
        print("[!] OCR 完全无法定位选项，改用四等分估算位置（建议重框选项区域，紧贴 A~D 四行）")
        points = grid_option_points(option_region)
    else:
        print(f"[选项定位] 方式：{source}")
    x, y = points[label]
    time.sleep(0.3)
    pyautogui.moveTo(x, y, duration=0.2)         # 先显式移动到目标坐标
    time.sleep(0.15)                             # 移动与点击之间的短暂延迟
    pyautogui.click()
    pyautogui.moveTo(pyautogui.size()[0]-1,y,duration=0.3)
    time.sleep(0.3)


def handle_answer(answer, pattern, option_region):
    if answer == "finished":
        return "finished"
    if answer in ("A", "B", "C", "D"):
        if pattern:
            click_option(answer, option_region)
            time.sleep(0.5)
        else:
            print(f"[仅识别模式] 本题答案：{answer}（未移动鼠标，请手动点击进入下一题）")
        return "clicked"
    print("[!] 本题返回 error，未作答，请留意界面状态")
    return "error"


def answer_question(regions, pattern):
    """对屏幕上当前这道题执行一次『并行预定位 → screen-2 问 AI → 作答』；返回 AI 清洗后的答案"""
    if pattern:
        start_option_prefetch(regions["options"])
    answer = screen2(regions["question"])
    handle_answer(answer, pattern, regions["options"])
    return answer

# ================= 第六步：Q 键退出监听 =================

exit_event = threading.Event()
stop_event = threading.Event()   # 用户确认退出后置位，主线程据此 break 结束程序
_last_q_time = None              # 上一次按下 Q 的时间，用于判断 3 秒内连按两次
_q_down = False                  # Q 是否仍被按住，过滤长按产生的自动重复按键


def confirm_exit():
    """子线程：询问是否确认退出"""
    answer = console_input("\n你按下了 Q 键，确定要退出吗？（Y/y 或 N/n）").strip().lower()
    if answer == "y":
        print("已确认退出，程序即将结束。")
        stop_event.set()     # 通知主线程退出主循环；本线程随之返回结束
        return
    exit_event.clear()
    print("已取消退出，继续答题…")


def on_press(key):
    global _last_q_time, _q_down
    # 字母键是 KeyCode 对象，字符要从 key.char 取；特殊键没有 char 属性，用 getattr 兜底
    char = getattr(key, "char", None)
    if not (isinstance(char, str) and char.lower() == "q"):
        return
    if _q_down:                 # 过滤长按 Q 时系统产生的自动重复按键
        return
    _q_down = True

    if prompt_busy():           # 有提示挂起时忽略 Q：防止抢输入，也防止输入内容里的 q 误触发
        return

    now = time.monotonic()
    if _last_q_time is not None and now - _last_q_time <= 3.0:
        exit_event.set()
        stop_event.set()
        print("\n检测到 3 秒内连按两次 Q，程序即将结束。")
        return False            # 返回 False，停止键盘监听线程

    _last_q_time = now          # 第一次按 Q：只记录时间，等待第二次


def on_release(key):
    global _q_down
    char = getattr(key, "char", None)
    if isinstance(char, str) and char.lower() == "q":
        _q_down = False


def start_keyboard_listener():
    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()
    return listener

# ================= 主流程（第三 ~ 五步） =================


def main():
    print("=" * 64)
    print(" DeepSeek 屏幕单选题自动作答工具")
    print("=" * 64)
    print("提示：运行过程中 3 秒内连按两次 Q 键即可退出。")

    init_ocr()
    pattern = acquire()          # pattern = 鼠标答题开关（True 点击 / False 只显示）

    regions = select_all_regions(pattern)

    listener = start_keyboard_listener()   # 保留引用，退出时好停掉

    prompt = "就绪了吗？（Y/y）"
    if not ask_confirm(prompt):
        while not ask_confirm(prompt):
            pass
    countdown(3, "即将开始，")

    old_raw, old_number = screen1(regions["item"])  # item-number
    current_answer = answer_question(regions, pattern)  # 记住当前题的答案，仅识别模式提示时要用
    if current_answer == "finished":
        print("答题完毕")
        return

    zero_count = 0
    reminded = False  # 仅识别模式：当前这道题是否已提示过"请手动勾选"
    quiet = False     # 仅识别模式：提醒打印后转入静默轮询，避免 [screen-1] 刷屏
    while True:
        while exit_event.is_set() and not stop_event.is_set():   # Q 暂停等待确认；已确认退出则直接跳出
            time.sleep(0.2)
        if stop_event.is_set():
            print("\n已退出答题主循环，程序结束。")
            break

        new_raw, new_number = screen1(regions["item"], verbose=not quiet)

        advanced = (
            old_number is not None
            and new_number is not None
            and abs(new_number - old_number) >= 1
        )
        if not advanced and new_raw != old_raw:            # 字符串比对兜底
            advanced = True

        if advanced:
            if quiet:                                      # 静默等待中检测A到变化，补打一行便于确认
                print(f"[screen-1] OCR 原文：{new_raw!r}，题号：{new_number}")
            quiet = False
            old_raw, old_number = new_raw, new_number
            zero_count = 0
            reminded = False
            current_answer = answer_question(regions, pattern)
            if current_answer == "finished":
                print("答题完毕")
                return
        else:
            if not pattern:
                # 仅识别模式：用户手动作答慢是正常节奏，不设 3 次上限，提示一次后一直等待
                if not reminded:
                    if current_answer in ("A", "B", "C", "D"):
                        print(f"\n[仅识别模式] 正确选项是：{current_answer}，请手动勾选选项。")
                    else:
                        print(f"\n[仅识别模式] 本题 AI 返回 {current_answer}，无法给出答案，请手动作答。")
                    print("程序会一直等待题号变化，不会催促你调整区域（随时可按 Q 退出）。")
                    reminded = True
                    quiet = True                           # 从下一次轮询起静默，只等题号变化
                time.sleep(1)
                continue
            zero_count += 1
            if zero_count >= 3:
                print("\n[error] 题号连续 3 次没有变化，程序一直停留在这道题上。")
                print("可能原因：题号区域框得太小（如 14/100 只框到了 1）、界面被遮挡、页面卡住。")
                regions = reconfigure_regions(regions, pattern)     # 不用重启，直接重新框选
                if not ask_confirm(prompt):
                    while not ask_confirm(prompt):
                        pass
                zero_count = 0
                reminded = False
                old_raw, old_number = screen1(regions["item"])
                current_answer = answer_question(regions, pattern)  # 重新框选后立刻把当前这道题重答一遍
                if current_answer == "finished":
                    print("答题完毕")
                    return
            else:
                time.sleep(3)

    listener.stop()   # 主循环退出后停掉键盘监听，程序正常结束

if __name__ == "__main__":
    main()