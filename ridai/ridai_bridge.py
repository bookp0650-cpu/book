#!/usr/bin/env python3
"""理大祭: ロボットと、ゲーム(手元PCのブラウザ)をつなぐ。launch とは別の端末で動かす。

流れ:
    1. (別の端末で)  ./ridai_launch.sh   ← ロボットを起動。準備完了のあと、開始の合図を待つ
    2. (この端末で)  ./ridai_go.sh        ← 「Enter」を待つ
    3. Enter を押すと、同時に
         ・ロボットへ /ridai_start を送る(ロボットが動き出す)
         ・ゲームへ POST /api/begin を送る(ブラウザが抽選+タイマースタート)
    4. ロボットが最後の本を取り終えて初期姿勢まで戻ったら(/retrieval_done が冊数ぶん届いたら)、
       ゲームへ POST /api/robot_done を送る(ロボットのタイマーが止まる)
    5. 次のプレイは、ロボットを起動し直して(1)、もう一度 Enter

使い方:
    ./ridai_go.sh                       ゲームの宛先は GAME_HOST(既定 192.168.0.103)
    ./ridai_go.sh --game 192.168.2.101  宛先を指定する(本番のTP-Link側など)
    ./ridai_go.sh --books 3             取る冊数を指定する(省略時は master_current.json の冊数)
    ./ridai_go.sh --no-ros              ROSなしで、ゲームとの通信だけを試す
                                        (Enter=begin / d + Enter=robot_done)
"""
import argparse
import json
import os
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent                                   # pro_hand_book_python
DEFAULT_GAME = os.environ.get("GAME_HOST", "192.168.0.103")
CONFIG = WORK / "Retrieval_integration.yaml"
DEFAULT_MASTER = WORK / "master_json" / "master_current.json"


def book_count():
    """今回ロボットが取る冊数(launch が書き出した master_current.json の冊数)。"""
    path = DEFAULT_MASTER
    try:
        import yaml
        cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8")) or {}
        sel = ((cfg.get("books") or {}).get("ridai_launch") or {}).get("selected_file")
        if sel:
            path = Path(sel).expanduser()
    except Exception:
        pass
    try:
        return len(json.loads(path.read_text(encoding="utf-8")))
    except Exception as e:
        print(f"  [NG] {path} を読めません: {e}")
        return 0


def post(url, what):
    """ゲームへ POST する。失敗してもロボットの動作には影響しない(表示だけ出す)。"""
    try:
        req = urllib.request.Request(url, data=b"{}", method="POST",
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=3) as r:
            r.read()
        print(f"  [OK] ゲームへ送信しました: {what}")
        return True
    except Exception as e:
        print(f"  [NG] ゲームへ送信できません({what}): {e}")
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default=DEFAULT_GAME, help="ゲームを動かしているPCのIP(既定: 環境変数 GAME_HOST か 192.168.0.103)")
    ap.add_argument("--port", type=int, default=8010)
    ap.add_argument("--books", type=int, default=None, help="取る冊数(省略時は master_current.json の冊数)")
    ap.add_argument("--no-ros", action="store_true", help="ROSなし。ゲームとの通信だけを試す")
    args = ap.parse_args()
    base = f"http://{args.game}:{args.port}"

    lock = threading.Lock()
    st = {"armed": False, "count": 0, "need": 0, "sent": False}
    pub = msg = None

    if not args.no_ros:
        try:
            import rclpy
            from std_msgs.msg import Bool
        except ImportError:
            raise SystemExit("rclpy を読み込めません。ROSの環境を読み込んでから実行してください(./ridai_go.sh を使うと自動で読み込みます)")
        rclpy.init()
        node = rclpy.create_node("ridai_bridge")
        pub = node.create_publisher(Bool, "/ridai_start", 10)
        msg = Bool()
        msg.data = True

        def on_done(m):
            if not m.data:
                return
            with lock:
                if not st["armed"] or st["sent"]:
                    return
                st["count"] += 1
                c, need = st["count"], st["need"]
                finished = need > 0 and c >= need
                if finished:
                    st["sent"] = True
            print(f"  ロボット: {c} / {need} 冊 取り終え")
            if finished:
                print("  ロボットが最後の本まで取り終えました")
                threading.Thread(target=post, args=(base + "/api/robot_done", "robot_done"), daemon=True).start()

        node.create_subscription(Bool, "/retrieval_done", on_done, 10)
        threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()

    print(f"ゲームの宛先: {base}")
    print("ブラウザのゲームを開いたまま、ロボットの launch の準備ができたら Enter を押してください。")
    try:
        while True:
            line = input("\n[Enter] ロボットとタイマーを同時にスタート: ")
            if args.no_ros and line.strip().lower() == "d":
                post(base + "/api/robot_done", "robot_done")
                continue
            need = args.books if args.books is not None else book_count()
            with lock:
                st.update(armed=True, count=0, need=need, sent=False)
            print(f"スタート! ロボットが取る冊数: {need}")
            # ゲームへの通知は別スレッドで同時に(通信の待ちでロボットの開始が遅れないように)
            threading.Thread(target=post, args=(base + "/api/begin", "begin"), daemon=True).start()
            if pub is not None:
                for _ in range(3):          # 取りこぼし防止に3回(受け取る側は何回届いても同じ)
                    pub.publish(msg)
                    time.sleep(0.05)
                print("  /ridai_start を送りました")
            if need == 0:
                print("  冊数が分かりません(master_current.json を確認してください)。ロボットのタイマーは止まりません")
    except (EOFError, KeyboardInterrupt):
        print("\n終了します")


if __name__ == "__main__":
    main()
