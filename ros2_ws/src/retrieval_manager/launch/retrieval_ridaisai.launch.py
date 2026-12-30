
import ast
import json
import random
import re
from pathlib import Path

import yaml
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    OpaqueFunction,
    TimerAction,
)
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


BASE_DIR = "/home/book/pro_book_SAM3/pro_hand_book_python"
PYTHON = BASE_DIR + "/.pro_hand_book_fixed/bin/python3"

INTEGRATION_SCRIPT = (
    Path(BASE_DIR) / "Retrieval_integration_SAM3_ridai_festival.py"
)

# =========================================================
# 今回取り出す本
#
# launch 起動時に1回だけ(ノード起動前に)、Retrieval_integration.yaml の
# books.master_file から本を選び、books.ridai_launch.selected_file に書き出す。
# 各ノード(trigger / 統合プログラム)は selected_file を読む。
# (respawn ではこの処理は呼び直されないので、
#  自動復帰で本が選び直されることはない)
#
#   books.ridai_launch.random: false → 上から順に選ぶ / true → ランダムに選ぶ
#   books.ridai_launch.count : all   → 全部         / 整数 → その冊数
#
# master_file はファイルならその1つ、フォルダなら中の全 *.json をまとめて使う。
# =========================================================
# yaml に books.ridai_launch.selected_file が無いときの書き出し先
DEFAULT_SELECTED_FILE = (
    Path(BASE_DIR) / "master_json" / "master_current.json"
)
COUNT_ALL = "all"
# random: true のとき、選んだ本が _is_valid_order の条件を満たすか判定するか。
# 一時的に False: SI_2026 は11冊で bookshelf_ID の3桁目が3種類しかなく、
# 10冊選ぶと「3桁目がすべて異なる」を満たせないため。
CHECK_PICK_CONDITIONS = False
# ランダムに選び直す回数の上限(条件を満たす組み合わせが無いときの無限ループ防止)
MAX_PICK_ATTEMPTS = 100000


def get_lift_failure_mode():
    """
    統合プログラムのLIFT_FAILURE_MODEを読み取る。
    統合プログラム自体は実行しない。
    """
    tree = ast.parse(
        INTEGRATION_SCRIPT.read_text(encoding="utf-8")
    )

    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = (
                node.targets
                if isinstance(node, ast.Assign)
                else [node.target]
            )

            for target in targets:
                if (
                    isinstance(target, ast.Name)
                    and target.id == "LIFT_FAILURE_MODE"
                ):
                    value = ast.literal_eval(node.value)

                    if not isinstance(value, bool):
                        raise ValueError(
                            "LIFT_FAILURE_MODE は True または False にしてください"
                        )

                    return value

    raise RuntimeError(
        f"LIFT_FAILURE_MODE が見つかりません: {INTEGRATION_SCRIPT}"
    )


def _shelf_parts(book):
    """bookshelf_ID "1-3-3-4" → ["1", "3", "3", "4"]。4桁でなければ None。"""
    if not isinstance(book, dict):
        return None
    parts = str(book.get("bookshelf_ID", "")).strip().split("-")
    if len(parts) != 4 or not all(p.strip() for p in parts):
        return None
    return [p.strip() for p in parts]


def _shelf_sort_key(book):
    """
    bookshelf_ID を桁ごとに数値として比較するためのキー。
    ("1-1-10-1" が "1-1-2-1" より後になるよう、文字列ではなく数値で比べる)
    数字でない桁があっても落ちないよう、(0, 数値) / (1, 文字列) の組にする。
    """
    return tuple(
        (0, int(p)) if p.isdigit() else (1, p)
        for p in _shelf_parts(book)
    )


def _is_valid_order(books):
    """
    選んだ本の並び(1冊目, 2冊目, 3冊目)が条件を満たすか。

    条件1: 3冊の bookshelf_ID の3桁目がすべて異なる
    条件2: 1冊目と2冊目の2桁目が同じなら、3冊目の2桁目はそれと異なる
    """
    parts = [_shelf_parts(b) for b in books]

    third = [p[2] for p in parts]
    if len(set(third)) != len(third):
        return False

    if len(parts) >= 3:
        second = [p[1] for p in parts]
        if second[0] == second[1] and second[2] == second[0]:
            return False

    return True


def read_master_json(path):
    """master JSON(本のリスト)を1つ読む。末尾カンマを許容する。"""
    text = path.read_text(encoding="utf-8")
    text = re.sub(r",(\s*[\]}])", r"\1", text)  # 末尾カンマを許容
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"JSON の読み込みに失敗しました: {path}\n{exc}") from exc

    if not isinstance(data, list):
        raise RuntimeError(f"master JSON の最上位がリストではありません: {path}")

    return data


def write_master_current(books, out_path):
    """今回の本を out_path に書き出す。"""
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(books, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    tmp.replace(out_path)  # 書きかけのファイルを残さない


def _resolve_path(config_path, raw_path):
    """yaml 内のパスを解決する(相対パスは yaml のあるフォルダ基準)。"""
    path = Path(str(raw_path)).expanduser()
    if not path.is_absolute():
        path = config_path.parent / path
    return path.resolve()


def load_books_config(config_path):
    """Retrieval_integration.yaml の books セクションを読む。"""
    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    return config.get("books") or {}


def load_source_books(source):
    """
    source(ファイル or フォルダ)の master JSON を読み、1つのリストにまとめて返す。
    フォルダなら中の全 *.json をファイル名順にまとめる。
    戻り値: ([(book, ファイル名), ...], ファイル数)
    """
    if source.is_file():
        json_files = [source]
    elif source.is_dir():
        json_files = sorted(source.glob("*.json"))
    else:
        raise RuntimeError(f"master_file が見つかりません: {source}")
    if not json_files:
        raise RuntimeError(f"JSON ファイルがありません: {source}")

    books = []
    for path in json_files:
        books.extend((b, path.name) for b in read_master_json(path))

    return books, len(json_files)


def parse_random(raw):
    """books.ridai_launch.random を bool にする(true/false。yaml の TRUE/FALSE も可)。"""
    if isinstance(raw, bool):
        return raw
    text = str(raw).strip().lower()
    if text in ("true", "yes", "on", "1"):
        return True
    if text in ("false", "no", "off", "0"):
        return False
    raise RuntimeError(f"books.ridai_launch.random は true / false にしてください: {raw!r}")


def parse_count(raw):
    """books.ridai_launch.count を解釈する。all → None(全部)、整数 → その冊数。"""
    if str(raw).strip().lower() == COUNT_ALL:
        return None
    if not isinstance(raw, bool):
        try:
            count = int(str(raw).strip())
        except ValueError:
            count = 0
        if count >= 1:
            return count
    raise RuntimeError(
        f"books.ridai_launch.count は {COUNT_ALL} か1以上の整数にしてください: {raw!r}"
    )


def pick_in_order(books, count):
    """上から順に count 冊(None なら全部)。選ばない・並べ替えない・除外しない。"""
    if count is None:
        return books
    if len(books) < count:
        raise RuntimeError(
            f"books.ridai_launch.count={count} ですが、本が {len(books)} 冊しかありません"
        )
    return books[:count]


def pick_random(books, count):
    """
    ランダムに count 冊(None なら全部を並べ替え)選ぶ。
    CHECK_PICK_CONDITIONS が True なら、条件を満たすまで選び直す。
    (候補が数百冊あると全組み合わせの列挙は重すぎるため。
     この方法でも、条件を満たす組み合わせはどれも同じ確率で選ばれる)
    戻り値: (選んだ本, 何回目で決まったか)
    """
    # trigger がスキップする不正データや、4桁でない bookshelf_ID を除く
    valid_books = [(b, name) for b, name in books if _shelf_parts(b) is not None]
    skipped = len(books) - len(valid_books)
    if skipped:
        print(f"[LAUNCH] bookshelf_ID が不正な {skipped} 件を候補から除外しました")

    if count is None:
        count = len(valid_books)
    if len(valid_books) < count:
        raise RuntimeError(
            f"books.ridai_launch.count={count} ですが、候補の本が {len(valid_books)} 冊しかありません"
        )

    for attempt in range(1, MAX_PICK_ATTEMPTS + 1):
        picked = random.sample(valid_books, count)
        if not CHECK_PICK_CONDITIONS or _is_valid_order([b for b, _ in picked]):
            return picked, attempt

    raise RuntimeError(
        f"{MAX_PICK_ATTEMPTS} 回選び直しても条件を満たす {count} 冊が見つかりませんでした"
    )


def prepare_books(context):
    """
    yaml の books.ridai_launch.random / books.ridai_launch.count に従って master_file から本を選び、
    books.ridai_launch.selected_file に書き出す。

    OpaqueFunction から呼ばれる。actions の先頭近くに置いているので、
    trigger / 統合プログラムを起動する前に1回だけ実行される。
    """
    config_path = Path(
        LaunchConfiguration("config_path").perform(context)
    ).expanduser().resolve()
    books_cfg = load_books_config(config_path)
    ridai_cfg = books_cfg.get("ridai_launch") or {}

    master_file = books_cfg.get("master_file")
    if not master_file:
        raise RuntimeError(f"books.master_file が設定されていません: {config_path}")
    source = _resolve_path(config_path, master_file)
    out_path = _resolve_path(
        config_path,
        ridai_cfg.get("selected_file") or DEFAULT_SELECTED_FILE,
    )
    use_random = parse_random(ridai_cfg.get("random", False))
    count = parse_count(ridai_cfg.get("count", COUNT_ALL))

    print("========================================")
    print(f"[LAUNCH] config: {config_path}")
    print(
        f"[LAUNCH] books.ridai_launch.random = {use_random}, "
        f"books.ridai_launch.count = {COUNT_ALL if count is None else count}"
    )

    books, file_count = load_source_books(source)
    if not books:
        raise RuntimeError(f"本が1冊もありません: {source}")
    print(f"[LAUNCH] 原本: {source} ({file_count} ファイル, {len(books)} 冊)")

    if use_random:
        picked, attempt = pick_random(books, count)
        how = f"ランダム, {attempt} 回目で決定"
    else:
        picked = pick_in_order(books, count)
        how = "上から順"

    write_master_current([b for b, _ in picked], out_path)

    print(f"[LAUNCH] 今回の本 {len(picked)}冊 ({how}) → {out_path}")
    for i, (b, name) in enumerate(picked, 1):
        book_name = b.get("book_name") if isinstance(b, dict) else b
        shelf = b.get("bookshelf_ID") if isinstance(b, dict) else "?"
        print(f"[LAUNCH]   {i}: {book_name} ({shelf}) [{name}]")

    print("========================================")
    return []


def generate_launch_description():
    config_path = LaunchConfiguration("config_path")

    lift_failure_mode = get_lift_failure_mode()

    print("========================================")
    print(f"[LAUNCH] LIFT_FAILURE_MODE = {lift_failure_mode}")

    if lift_failure_mode:
        print("[LAUNCH] height_controller 起動スキップ（上下機構故障モード）")
    else:
        print("[LAUNCH] height_controller 起動（通常モード）")

    print("========================================")

    # ==========================================
    # 出庫管理ノード
    # ==========================================
    retrieval_manager = ExecuteProcess(
        cmd=[
            PYTHON,
            "-u",
            BASE_DIR
            + "/ros2_ws/src/retrieval_manager/retrieval_manager/"
            + "retrieval_list_trigger_ridaisai.py",
            "--ros-args",
            "-p",
            ["config_path:=", config_path],
            "-p",
            "initial_wait_sec:=2.0",
            "-p",
            "after_shelf_id_wait_sec:=0.5",
        ],
        name="retrieval_list_trigger_ridaisai",
        output="screen",
    )

    # ==========================================
    # 出庫統合プログラム
    # ==========================================
    retrieval_integration = ExecuteProcess(
        cmd=[
            "bash",
            "-lc",
            "exec "
            + PYTHON
            + " -u "
            + str(INTEGRATION_SCRIPT)
            + " < /dev/tty",
        ],
        cwd=BASE_DIR,
        name="retrieval_integration_ridaisai",
        output="screen",
        emulate_tty=True,
        respawn=True,
        respawn_delay=2.0,
    )

    # ==========================================
    # 起動するノード一覧
    # ==========================================
    actions = [
        DeclareLaunchArgument(
            "config_path",
            default_value=BASE_DIR + "/Retrieval_integration.yaml",
            description="Path to Retrieval_integration.yaml",
        ),
        # 今回の本を準備する(モードは yaml の books.mode)。
        # actions は上から順に実行されるので、必ずノード起動より前に動く。
        OpaqueFunction(function=prepare_books),
        retrieval_manager,
    ]

    # 上下機構が正常な場合のみ起動
    if not lift_failure_mode:
        actions.append(
            Node(
                package="iai_cylinder",
                executable="height_controller",
                name="height_controller",
                output="screen",
            )
        )

    # 統合プログラムは故障モードでも起動
    actions.append(
        TimerAction(
            period=2.0,
            actions=[retrieval_integration],
        )
    )

    return LaunchDescription(actions)
