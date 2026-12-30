"""理大祭用: 5冊を出題し、スタートの直後から、取った本をカメラで1冊目から順にISBN照合する。

ブラウザ全画面で表示する(http://localhost:8000)。結果は results/ にExcelで保存。

流れ:
    抽選 → 5冊を画面に表示 → 開始(タイマースタート。同時にカメラが映る)
    → 取った本を1冊目から順にカメラにかざす → 5冊全部○になった瞬間にタイマー自動停止 → 結果
    読み取る本(いま光っている本)以外を読むと、画面全体に × と +30秒 が出て、タイムに30秒加算。
    正解の本を読むまで次の本には進まない。(ロボットの答え合わせは同じ順番だが、タイム加算なし)
    読み取りはバーコード(pyzbar)と、本に印字されたISBN番号のOCR(rapidocr)の両方を使う。

操作(ブラウザ画面で):
    Space : 状況に応じて 抽選 / 開始 / (読み取り中は)途中終了
    < >   : 読み取る本を前/次の未確認の本に変える(, . や ← → でも可)
    1〜5  : その番号の本を読み取る本にする
    O     : 読み取る本を手動で○にする(カメラで読めないときの保険。加算なし)
    N     : 新しい5冊を抽選しなおす(プレイ中は破棄)
    F     : 全画面

ロボット側から合図を送る場合(C案):
    curl -X POST http://localhost:8000/api/start    # 開始(タイマースタート)
    curl -X POST http://localhost:8000/api/done     # 途中でタイマーを止めて終了(通常は全部○で自動停止)

使い方(ターミナルは pro_hand_book_python で開く前提。どこから実行しても動く):
    python ../理大祭/ridaisai_game.py [--master master_RIDAI_human_json] [--robot-master patterns/ridai_patterns_10.json] [--camera 1] [--focus 30] [--no-camera] [--no-ocr] [--seed 123] [--port 8000]
    (カメラ番号・ピントの既定値は、このファイル先頭の CAMERA_INDEX / DEFAULT_FOCUS)

ピント調整: ブラウザ画面で [ / ] キー(現在値は画面下に表示)。良い値が分かったら DEFAULT_FOCUS に書く。
"""
import argparse
import glob
import json
import queue
import random
import re
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).parent
N_BOOKS = 5             # 1回に出題する冊数
PENALTY_SEC = 30        # 間違った本を読んだときに加算する秒数
STATE_FILE = HERE / "deck_state.json"   # 次に出すパターン番号の記録

# ---- ここを書き換えれば、起動時の引数を省略できる(引数を指定した場合はそちらが優先) ----
CAMERA_INDEX = 0        # 使うカメラの番号
DEFAULT_FOCUS = 70      # ピント固定値。None ならオートフォーカス([ ] キーを押した時点で固定に切替)
FOCUS_STEP = 5          # [ ] キー1回あたりのピント変化量


# ---------- ISBN (scan_books.py から必要分だけ流用。winsound等のWindows依存は持ち込まない) ----------
def isbn10_to_13(isbn10):
    body = "978" + isbn10[:9]
    s = sum(int(c) * (1 if i % 2 == 0 else 3) for i, c in enumerate(body))
    return body + str((10 - s % 10) % 10)


def is_valid_isbn13(code):
    if not re.fullmatch(r"\d{13}", code):
        return False
    s = sum(int(c) * (1 if i % 2 == 0 else 3) for i, c in enumerate(code[:12]))
    return (10 - s % 10) % 10 == int(code[12])


def normalize_isbn(raw):
    """ハイフン・空白を除き、ISBN-10なら13桁へ変換する。"""
    s = re.sub(r"[\s\-]", "", str(raw)).upper()
    return isbn10_to_13(s) if len(s) == 10 else s


def is_valid_isbn10(code):
    if not re.fullmatch(r"\d{9}[\dXx]", code):
        return False
    s = sum((10 - i) * (10 if c in "Xx" else int(c)) for i, c in enumerate(code))
    return s % 11 == 0


def extract_isbn(text):
    """OCR結果の文字列から、チェックディジットが正しいISBNを探して13桁で返す。"""
    for m in re.finditer(r"97[89](?:[\s\-]?\d){10}", text):
        code = re.sub(r"\D", "", m.group())
        if is_valid_isbn13(code):
            return code
    for m in re.finditer(r"ISBN[\s:：\-]*((?:\d[\s\-]?){9}[\dXx])", text, re.I):
        code = re.sub(r"[\s\-]", "", m.group(1)).upper()
        if not code.startswith(("978", "979")) and is_valid_isbn10(code):  # ISBN-13の誤読を除く
            return isbn10_to_13(code)
    return None


class IsbnOcr:
    """バーコードが無い本向け: 本に印字されたISBN番号をバックグラウンドでOCRして読み取る。

    読み間違い(=誤って +30秒)を避けるため、チェックディジットが正しく、かつ
    2回連続で同じ番号が読めたときだけ結果として採用する。
    """

    def __init__(self):
        from rapidocr import RapidOCR
        self.engine = RapidOCR(params={"Global.log_level": "critical"})
        self.busy = False
        self.prev = None
        self.results = queue.SimpleQueue()

    def submit(self, frame):
        if self.busy:
            return
        self.busy = True
        threading.Thread(target=self._run, args=(frame.copy(),), daemon=True).start()

    def _run(self, frame):
        try:
            out = self.engine(frame)
            isbn = extract_isbn(" ".join(out.txts or ()))
            if isbn and isbn == self.prev:
                self.results.put(isbn)
            self.prev = isbn
        except Exception as e:
            print(f"  OCR失敗: {e}")
        finally:
            self.busy = False


# ---------- マスター読み込み ----------
def load_master(path, dedupe=True):
    """dedupe=True: ISBNが不正・重複する本を除く(ランダム抽選用)。
    dedupe=False: 並び順がそのまま出題パターンになるので、1冊も除かない(不正なISBNがあればエラー)。"""
    p = Path(path)
    files = sorted(glob.glob(str(p / "*.json"))) if p.is_dir() else [str(p)]
    if not files:
        raise SystemExit(f"JSONが見つかりません: {path}")
    books, seen = [], set()
    for f in files:
        text = Path(f).read_text(encoding="utf-8")
        text = re.sub(r",(\s*[\]}])", lambda m: m.group(1), text)  # 末尾カンマ許容
        for b in json.loads(text):
            isbn = normalize_isbn(b.get("ISBN_number", ""))
            if not is_valid_isbn13(isbn):
                if dedupe:
                    continue
                raise SystemExit(f"ISBNが不正です(パターンがずれるため停止): {b.get('book_name')} {b.get('ISBN_number')}")
            if dedupe and isbn in seen:
                continue
            seen.add(isbn)
            vol = str(b.get("SPEC_2") or "").strip()
            books.append({
                "isbn": isbn,
                "title": b["book_name"] + (f" {vol}巻" if vol else ""),
                "author": b.get("SPEC_1", ""),
                "label": b.get("display_name", ""),
                "shelf": b.get("bookshelf_ID", ""),
            })
    print(f"マスター: {len(files)}ファイル / {len(books)}冊" + ("(ISBN重複・不正を除外)" if dedupe else ""))
    return books


# ---------- ゲーム状態 ----------
class Game:
    def __init__(self, master, robot_master=None, seed=None, random_mode=False, start=None):
        """master: 人間(お客さん)に取らせる本の一覧 / robot_master: ロボットが取る本の一覧。
        人間とロボットは別の本を取る。同じ番号のパターンどうしを組にして出題する。"""
        self.master = master
        self.robot_master = robot_master if robot_master is not None else master
        self.fixed_seed = seed
        self.random_mode = random_mode
        self.lock = threading.Lock()
        # 順番モード: JSONの上から5冊ずつを1パターンとして、順番に出題する(余りの本は使わない)
        self.sets = self._split(master, "人間")
        self.robot_sets = self._split(self.robot_master, "ロボット")
        if not random_mode:
            if not self.sets or not self.robot_sets:
                raise SystemExit(f"本が{N_BOOKS}冊に満たないため出題できません"
                                 f"(人間 {len(master)}冊 / ロボット {len(self.robot_master)}冊)")
            if len(self.sets) != len(self.robot_sets):
                n = min(len(self.sets), len(self.robot_sets))
                print(f"警告: パターン数が違います(人間 {len(self.sets)} / ロボット {len(self.robot_sets)})。少ない方の{n}通りだけ使います")
                self.sets, self.robot_sets = self.sets[:n], self.robot_sets[:n]
            print(f"出題パターン: {len(self.sets)}通り(人間・ロボットとも、JSONの上から{N_BOOKS}冊ずつ)")
        # 次に出すパターン番号(0始まり)。再起動しても続きから出せるようファイルに保存する
        self.next_set = (start - 1) if start else self._load_state()
        self.set_label = ""
        self.reset()

    @staticmethod
    def _split(books, who):
        """本のリストを上から5冊ずつのパターンに分ける。余りは使わず、同じISBNが重なるパターンは警告する。"""
        sets = [books[i:i + N_BOOKS] for i in range(0, len(books) // N_BOOKS * N_BOOKS, N_BOOKS)]
        if len(books) % N_BOOKS:
            print(f"注意: {who}の{len(books)}冊は{N_BOOKS}の倍数でないため、最後の{len(books) % N_BOOKS}冊は出題されません")
        for no, s in enumerate(sets, 1):
            if len({b["isbn"] for b in s}) < N_BOOKS:
                print(f"警告: {who}のパターン{no}に同じISBNの本が複数あります(正誤判定がずれます)")
        return sets

    def _load_state(self):
        try:
            return int(json.loads(STATE_FILE.read_text(encoding="utf-8"))["next"])
        except (OSError, ValueError, KeyError):
            return 0

    def _save_state(self):
        try:
            STATE_FILE.write_text(json.dumps({"next": self.next_set}), encoding="utf-8")
        except OSError as e:
            print(f"パターン番号を保存できませんでした: {e}")

    def reset(self):
        # idle / ready / running / scan / finished(人間の結果) / robot_scan / robot_finished
        self.phase = "idle"
        self.books = []          # 人間が取る5冊
        self.robot_books = []    # ロボットが取る5冊(人間とは別の本)
        self.found = {}          # お題の何番目(0始まり)か -> 確認された順番(1始まり)
        self.wrong = []          # お題にない本を読んだ記録 [{"isbn", "title"}]
        self.rfound, self.rwrong = {}, []   # ロボット側の同じ記録
        self.cur = self.rcur = 0            # いま読み取る本の番号(0始まり。人間 / ロボット)
        self.last_wrong = (None, 0.0)       # 直近の間違いの(ISBN, 時刻)。同じ本を持ち続けた時の二重加算防止
        self.robot_t0 = self.robot_end = None
        self.t0 = self.pick_sec = self.game_end = None
        self.last = None         # 直近の判定(画面の○×演出用)
        self.seq = 0
        self.set_label = ""      # 画面・Excelに出す「どの組み合わせか」
        self.saved_path = None

    # --- 操作 ---
    def draw(self):
        self.reset()
        if self.random_mode:
            seed = self.fixed_seed if self.fixed_seed is not None else random.randrange(10**6)
            self.books = random.Random(seed).sample(self.master, N_BOOKS)
            self.robot_books = random.Random(seed).sample(self.robot_master, N_BOOKS)
            self.set_label = f"seed {seed}"
        else:
            # 抽選しなおし(N)でも、まだ開始していなければ同じパターンのまま
            no = self.next_set % len(self.sets)
            self.books = self.sets[no]
            self.robot_books = self.robot_sets[no]
            self.set_label = f"パターン {no + 1}/{len(self.sets)}"
        self.phase = "ready"

    def start(self):
        """タイマースタート(5冊を取りに行く)。開始した時点でこのパターンを使用済みにする。"""
        if self.phase != "ready":
            return
        self.t0, self.phase = time.time(), "running"
        if not self.random_mode:
            self.next_set = (self.next_set + 1) % len(self.sets)
            self._save_state()

    def done(self):
        """途中でタイマーを止めて終了する(ロボット等から /api/done で呼べる)。通常は全部○で自動停止する。"""
        self.finish()

    def _side(self):
        """確認中の側(人間 / ロボット)の状態を返す: (found, wrong, books, master, 現在の番号)。
        ロボットは人間とは別の本・別のマスターで照合する。"""
        if self.phase == "running":
            return self.found, self.wrong, self.books, self.master, self.cur
        return self.rfound, self.rwrong, self.robot_books, self.robot_master, self.rcur

    def _set_cur(self, i):
        if self.phase == "running":
            self.cur = i
        else:
            self.rcur = i

    def _next_unfound(self, start, step):
        """start から step(+1/-1)方向に、未確認の本の番号を探す(端は折り返す)。無ければ None。"""
        found, _, books, _, _ = self._side()
        for k in range(1, len(books) + 1):
            i = (start + step * k) % len(books)
            if i not in found:
                return i
        return None

    def judge(self, scanned_isbn=None, manual_ok=False):
        """scan / robot_scan 中に呼ぶ。いま読み取る本(cur)と照合する。
        一致 → 正解して次の未確認の本へ。不一致 → 間違い(人間は +PENALTY_SEC 秒)で、cur は動かない。
        manual_ok=True なら、カメラ無しで cur の本を正解にする(加算なし)。"""
        if self.phase not in ("running", "robot_scan"):
            return False
        found, wrong, books, master, cur = self._side()
        target = books[cur]
        if manual_ok:
            scanned_isbn = target["isbn"]
        now = time.time()
        if scanned_isbn == target["isbn"]:
            found[cur] = len(found) + 1
            ok, title, penalty = True, target["title"], 0
            nxt = self._next_unfound(cur, +1)
            if nxt is not None:
                self._set_cur(nxt)
        else:
            if any(b["isbn"] == scanned_isbn and i in found for i, b in enumerate(books)):
                return False   # 確認済みの本が映り続けているだけ。何もしない
            # 同じ間違った本を持ち続けている間は、2回目以降を加算しない(5秒映らなくなったら再び有効)
            same = scanned_isbn == self.last_wrong[0] and now - self.last_wrong[1] < 5
            self.last_wrong = (scanned_isbn, now)
            if same:
                return False
            got = next((b for b in master + self.master if b["isbn"] == scanned_isbn), None)
            title = got["title"] if got else f"(未登録) {scanned_isbn}"
            wrong.append({"isbn": scanned_isbn, "title": title})
            ok = False
            penalty = PENALTY_SEC if self.phase == "running" else 0   # ロボットはタイムを計らないので加算なし
        self.seq += 1
        self.last = {"seq": self.seq, "ok": ok, "got_title": title, "penalty": penalty}
        if len(found) >= N_BOOKS:
            self.finish()
        return True

    def move_target(self, step=None, index=None):
        """読み取る本を変える。step=±1 で前/次の未確認の本、index で番号指定(0始まり)。"""
        if self.phase not in ("running", "robot_scan"):
            return
        found, _, books, _, cur = self._side()
        if index is not None:
            if 0 <= index < len(books) and index not in found:
                self._set_cur(index)
        elif step:
            nxt = self._next_unfound(cur, 1 if step > 0 else -1)
            if nxt is not None:
                self._set_cur(nxt)

    def total_sec(self):
        """人間のタイム = 取得にかかった秒数 + 間違えた回数 × PENALTY_SEC。"""
        return None if self.pick_sec is None else self.pick_sec + PENALTY_SEC * len(self.wrong)

    def finish(self):
        """確認を終えて結果を確定する(5冊そろった時、または確認終了の操作)。
        人間の確認が終わったら finished、ロボットの確認が終わったら robot_finished になる。"""
        if self.phase == "running":   # 全部○になった(または手動で終了した)ので、ここでタイマーを止める
            self.game_end = time.time()
            self.pick_sec = self.game_end - self.t0
            self.phase = "finished"
        elif self.phase == "robot_scan":
            self.robot_end = time.time()
            self.phase = "robot_finished"
        else:
            return
        self.save_excel()

    def start_robot(self):
        """人間の結果を見せた後、ロボットが取った同じ5冊の答え合わせを始める(カメラで1冊目から順にスキャン)。"""
        if self.phase != "finished":
            return
        self.robot_t0 = time.time()
        self.rcur = 0
        self.last_wrong = (None, 0.0)
        self.phase = "robot_scan"

    # --- 表示用 ---
    def snapshot(self):
        items = []
        human_done = self.phase in ("finished", "robot_scan", "robot_finished")
        for i, b in enumerate(self.books):
            if i in self.found:
                ok = True
            else:
                ok = False if human_done else None
            items.append({"title": b["title"], "author": b["author"], "label": b["label"],
                          "ok": ok, "order": self.found.get(i)})
        ritems = []   # ロボットが取る5冊(人間とは別の本)
        for i, b in enumerate(self.robot_books):
            if i in self.rfound:
                rok = True
            else:
                rok = False if self.phase == "robot_finished" else None
            ritems.append({"title": b["title"], "author": b["author"], "label": b["label"],
                           "ok": rok, "order": self.rfound.get(i)})
        return {
            "phase": self.phase, "items": items, "ritems": ritems, "set_label": self.set_label,
            "now": time.time(), "t0": self.t0 if self.phase == "running" else None,
            "pick_sec": round(self.pick_sec, 2) if self.pick_sec is not None else None,
            "n": N_BOOKS, "cur": self.cur, "rcur": self.rcur,
            "penalty": PENALTY_SEC * len(self.wrong),        # 加算された秒数の合計(人間)
            "total_sec": round(self.total_sec(), 2) if self.pick_sec is not None else None,
            "last": self.last, "correct": len(self.found), "wrong": len(self.wrong),
            "rcorrect": len(self.rfound), "rwrong": len(self.rwrong),
            "saved": self.saved_path,
        }

    # --- Excel ---
    def save_excel(self):
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Font, PatternFill

        out = HERE / "results"
        out.mkdir(exist_ok=True)
        # ロボットの確認後に再保存するときは、同じファイルに上書きする
        path = HERE / self.saved_path if self.saved_path else out / f"play_{datetime.now():%Y%m%d_%H%M%S}.xlsx"
        robot_done = self.phase == "robot_finished"
        wb = Workbook()
        ws = wb.active
        ws.title = "結果"
        head = ["No", "お題の本", "お題ISBN", "判定", "確認した順"]
        if robot_done:   # ロボットは人間とは別の本なので、お題の本もISBNも別の列に書く
            head += ["ロボットのお題", "ロボットISBN", "ロボット判定", "ロボット確認順"]
        ws.append(head)
        for i, b in enumerate(self.books):
            row = [i + 1, b["title"], b["isbn"], "○" if i in self.found else "×", self.found.get(i, "")]
            if robot_done:
                rb = self.robot_books[i]
                row += [rb["title"], rb["isbn"], "○" if i in self.rfound else "×", self.rfound.get(i, "")]
            ws.append(row)
        n = len(self.books)
        ws.append([])
        ws.append(["", "正解数", f'=COUNTIF(D2:D{n+1},"○")'])
        ws.append(["", "正解率", f"=C{n+3}/{n}"])
        ws.append(["", "所要秒数(開始〜全部○になるまで)", round(self.pick_sec, 2)])
        ws.append(["", "間違えた回数", len(self.wrong)])
        ws.append(["", f"加算秒数(間違い1回につき+{PENALTY_SEC}秒)", PENALTY_SEC * len(self.wrong)])
        ws.append(["", "最終タイム(取得秒数+加算秒数)", round(self.total_sec(), 2)])
        ws.append(["", "出題パターン", self.set_label])
        if robot_done:
            ws.append(["", "ロボット正解数", f'=COUNTIF(H2:H{n+1},"○")'])
            ws.append(["", "ロボット誤読数(お題以外を読んだ回数)", len(self.rwrong)])
        for w in self.wrong:
            ws.append(["", "間違えて読んだ本", f'{w["title"]} ({w["isbn"]})'])
        for w in self.rwrong:
            ws.append(["", "ロボットの誤読", f'{w["title"]} ({w["isbn"]})'])
        ws[f"C{n+4}"].number_format = "0%"
        for c in ws[1]:
            c.font = Font(bold=True, color="FFFFFF", name="Yu Gothic UI")
            c.fill = PatternFill("solid", fgColor="1F4E78")
            c.alignment = Alignment(horizontal="center")
        for col, w in zip("ABCDEFGHI", (5, 40, 16, 8, 12, 40, 16, 12, 14)):
            ws.column_dimensions[col].width = w
        wb.save(path)
        self.saved_path = str(path.relative_to(HERE))
        print(f"保存: {path}")


# ---------- カメラ(バーコード/ISBN読み取り) ----------
class Camera(threading.Thread):
    def __init__(self, game, index, focus=None, use_ocr=True):
        super().__init__(daemon=True)
        self.game, self.index, self.focus = game, index, focus
        self.jpeg = None
        self.use_ocr = use_ocr
        self.ocr = None          # 印字ISBNのOCR(run() の中で準備する)
        self.focus_delta = 0     # [ ] キーで加算。cv2のcapはカメラスレッドだけが触る

    def adjust_focus(self, direction):
        self.focus_delta += direction * FOCUS_STEP

    def _apply_focus(self, cap):
        import cv2
        delta, self.focus_delta = self.focus_delta, 0
        if not delta:
            return
        base = self.focus if self.focus is not None else (cap.get(cv2.CAP_PROP_FOCUS) or 0)
        self.focus = max(0, int(base + delta))
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        cap.set(cv2.CAP_PROP_FOCUS, self.focus)
        print(f"ピント: {self.focus}  (DEFAULT_FOCUS に書けば次回から固定)")

    def run(self):
        import platform
        import cv2
        from pyzbar import pyzbar

        cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW) if platform.system() == "Windows" \
            else cv2.VideoCapture(self.index)
        if not cap.isOpened():
            print(f"カメラ {self.index} を開けませんでした(--no-camera で手動判定のみ可)")
            usable = []
            for i in range(16):
                c = cv2.VideoCapture(i, cv2.CAP_DSHOW) if platform.system() == "Windows" else cv2.VideoCapture(i)
                if c.isOpened() and c.read()[0]:
                    usable.append(i)
                c.release()
            print(f"  画像を取得できるカメラ番号: {usable or 'なし'}  → --camera <番号> か CAMERA_INDEX で指定")
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        if self.focus is not None:
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
            cap.set(cv2.CAP_PROP_FOCUS, self.focus)
        if self.use_ocr:
            try:
                print("OCRを準備中...")
                self.ocr = IsbnOcr()
            except Exception as e:   # 未インストール等。バーコードだけで続ける
                print(f"OCRを使えません(バーコードのみで続行): {e}")
        last, last_t = None, 0.0

        def submit_code(code):
            nonlocal last, last_t
            if code == last and time.time() - last_t < 2:
                return
            last, last_t = code, time.time()
            with self.game.lock:
                self.game.judge(scanned_isbn=code)

        while True:
            self._apply_focus(cap)
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.1)
                continue
            found_barcode = False
            for bc in pyzbar.decode(frame):
                code = bc.data.decode("ascii", errors="ignore")
                x, y, w, h = bc.rect
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 3)
                if is_valid_isbn13(code) and code.startswith(("978", "979")):
                    found_barcode = True
                    submit_code(code)
            if self.ocr:
                # OCRは重いので、読み取り中(running / robot_scan)で、バーコードが読めなかったフレームだけ使う
                if not found_barcode and self.game.phase in ("running", "robot_scan"):
                    self.ocr.submit(frame)
                while not self.ocr.results.empty():
                    code = self.ocr.results.get()
                    if self.game.phase in ("running", "robot_scan"):
                        submit_code(code)
            # 確認中はカメラ画面を大きく映すので、表示用の画像も大きめにする
            small = cv2.resize(frame, (960, 540))
            self.jpeg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()


# ---------- HTTP ----------
def make_handler(game, cam):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body, ctype="application/json; charset=utf-8", code=200):
            if isinstance(body, (dict, list)):
                body = json.dumps(body, ensure_ascii=False).encode()
            elif isinstance(body, str):
                body = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def snap(self):
            d = game.snapshot()
            d["focus"] = cam.focus if cam else None
            d["camera"] = cam is not None
            return d

        def do_GET(self):
            if self.path == "/":
                self._send((HERE / "ridaisai_ui.html").read_text(encoding="utf-8"), "text/html; charset=utf-8")
            elif self.path == "/api/state":
                with game.lock:
                    self._send(self.snap())
            elif self.path.split("?")[0] == "/camera.mjpg" and cam:
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
                self.end_headers()
                try:
                    while True:
                        if cam.jpeg:
                            self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n"
                                             % len(cam.jpeg) + cam.jpeg + b"\r\n")
                        time.sleep(0.1)
                except ConnectionError:   # ブラウザが映像を閉じたとき(Windowsは ConnectionAbortedError)
                    pass
            else:
                self._send({"error": "not found"}, code=404)

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}") if n else {}
            except ValueError:
                return self._send({"error": "bad json"}, code=400)
            with game.lock:
                p = self.path
                if p == "/api/draw":
                    game.draw()
                elif p == "/api/start":
                    game.start()
                elif p == "/api/done":
                    game.done()
                elif p == "/api/judge":          # いま読み取る本を手動で正解にする(カメラ無し用)
                    game.judge(manual_ok=True)
                elif p == "/api/target":         # 読み取る本を変える {"dir": 1 か -1} または {"index": 0始まりの番号}
                    if isinstance(body.get("index"), int):
                        game.move_target(index=body["index"])
                    elif isinstance(body.get("dir"), int):
                        game.move_target(step=body["dir"])
                elif p == "/api/scan":           # テスト・外部読み取り用 {"isbn": "..."}
                    game.judge(scanned_isbn=normalize_isbn(body.get("isbn", "")))
                elif p == "/api/finish":         # 5冊そろう前に確認を終える
                    game.finish()
                elif p == "/api/robot":          # 人間の結果の後、ロボットの答え合わせを始める
                    game.start_robot()
                elif p == "/api/reset":
                    game.reset()
                elif p == "/api/focus":          # {"dir": 1 または -1}
                    if cam:
                        cam.adjust_focus(1 if body.get("dir", 0) > 0 else -1)
                else:
                    return self._send({"error": "not found"}, code=404)
                self._send(self.snap())

    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--master", default=str(HERE / "master_RIDAI_test.json"))
    ap.add_argument("--robot-master", default=str(HERE / "patterns" / "ridai_patterns_10.json"))
    ap.add_argument("--camera", type=int, default=CAMERA_INDEX)
    ap.add_argument("--focus", type=int, default=DEFAULT_FOCUS)
    ap.add_argument("--no-camera", action="store_true")
    ap.add_argument("--no-ocr", action="store_true", help="印字されたISBN番号のOCR読み取りを使わない(バーコードのみ)")
    ap.add_argument("--start", type=int, default=None, help="出題を何番目のパターンから始めるか(1始まり。省略時は前回の続き)")
    ap.add_argument("--random", action="store_true", help="順番ではなく、全体からランダムに5冊を選ぶ")
    ap.add_argument("--seed", type=int, default=None, help="--random と併用。指定すると毎回同じ5冊(リハーサル用)")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    game = Game(load_master(args.master, dedupe=args.random),
                load_master(args.robot_master, dedupe=args.random),
                args.seed, args.random, args.start)
    cam = None
    if not args.no_camera:
        cam = Camera(game, args.camera, args.focus, use_ocr=not args.no_ocr)
        cam.start()
    srv = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(game, cam))
    print(f"http://localhost:{args.port} をブラウザで開いてください(Ctrl+Cで終了)")
    srv.serve_forever()


if __name__ == "__main__":
    main()
