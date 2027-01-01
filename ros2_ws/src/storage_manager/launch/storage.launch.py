from pathlib import Path
from datetime import datetime
import json
import os
import re
import sys
import time

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, TimerAction, RegisterEventHandler
from launch.event_handlers import OnProcessIO, OnProcessExit
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

PROJECT_DIR = '/home/book/pro_book_SAM3/pro_hand_book_python'
CAPTURE_ROOT = Path(PROJECT_DIR) / 'captures_strage'


class StorageLogRouter:
    """Copy child-process output without replacing stdout or touching motion."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.log_dir = self.root / '_terminal_logs' / (
            datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + str(time.time_ns())
        )
        self.log_dir.mkdir(parents=True, exist_ok=False)
        self.run_path = self.log_dir / 'launch_all.txt'
        self.trial_path = None
        self.index = None
        self.buffers = {}
        self.ansi = re.compile(rb'\x1b\[[0-?]*[ -/]*[@-~]')
        print(f'[STORAGE LOG] all process output: {self.run_path}', flush=True)

    @staticmethod
    def append(path, text):
        with path.open('ab') as file:
            file.write(text)

    def record(self, name, stream, line):
        line = self.ansi.sub(b'', line).rstrip(b'\r\n')
        # Only the integration process may select a trial or directory.
        if name == 'storage_integration':
            begin = re.fullmatch(rb'\[STORAGE LOG BEGIN\] (\d+)', line.strip())
            if begin:
                self.index = int(begin.group(1))
                self.trial_path = self.log_dir / f'trial_{self.index:04d}_{time.time_ns()}.txt'
                self.trial_path.touch(exist_ok=False)
        out = f'[{name}][{stream}] '.encode() + line + b'\n'
        self.append(self.run_path, out)
        if self.trial_path is not None:
            self.append(self.trial_path, out)
        if name == 'storage_integration' and self.trial_path is not None:
            marker = b'[STORAGE LOG DIR] '
            if line.strip().startswith(marker):
                directory = Path(json.loads(line.strip()[len(marker):])).resolve()
                if directory.parent != self.root or not directory.is_dir():
                    raise ValueError(f'invalid capture directory: {directory}')
                dest = directory / 'terminal_log.txt'
                if dest.exists():
                    if not os.path.samefile(self.trial_path, dest):
                        raise FileExistsError(f'refusing to overwrite: {dest}')
                else:
                    # A hard link gives every retry folder the entire live trial log.
                    os.link(self.trial_path, dest)

    def output(self, name, stream, data):
        try:
            key = (name, stream)
            chunk = self.buffers.get(key, b'') + data
            lines = chunk.split(b'\n')
            self.buffers[key] = lines.pop()
            for line in lines:
                try:
                    self.record(name, stream, line)
                except Exception as exc:
                    print(f'[STORAGE LOG WARNING] {exc}', file=sys.stderr, flush=True)
        except Exception as exc:
            print(f'[STORAGE LOG WARNING] {exc}', file=sys.stderr, flush=True)
        return None

    def exited(self, name, code):
        for stream in ('stdout', 'stderr'):
            pending = self.buffers.pop((name, stream), b'')
            if pending:
                self.output(name, stream, pending + b'\n')
        self.output(name, 'launch', f'process exited: returncode={code}\n'.encode())
        return None


def generate_launch_description():
    config_path = LaunchConfiguration('config_path')
    router = StorageLogRouter(CAPTURE_ROOT)
    checkpoint = router.log_dir / "insertion.json"

    def process(resume):
        return ExecuteProcess(
            cmd=[
                'bash', '-lc',
                'exec ' + PROJECT_DIR + '/.pro_hand_book_fixed/bin/python3 -u '
                + PROJECT_DIR + '/Strage_integration_SAM3_image_merge.py < /dev/tty',
            ],
            cwd=PROJECT_DIR,
            additional_env={
                'BOOK_STORAGE_MANAGED': '1',
                'BOOK_STORAGE_FULL_LOG': '1',
                'BOOK_INSERT_STATE': str(checkpoint),
                'BOOK_RESUME_INSERT': '1' if resume else '0',
                'BOOK_STORAGE_CONFIG_PATH': config_path,
            },
            name='storage_integration',
            output='screen',
            emulate_tty=True,
            respawn=False,
        )
    storage_integration = process(False)
    manager = Node(
        package='storage_manager',
        executable='storage_list_trigger_node',
        name='storage_list_trigger_node',
        output='screen',
        parameters=[{'config_path': config_path, 'initial_wait_sec': 2.0}],
    )
    lift = Node(
        package='iai_cylinder',
        executable='height_controller',
        name='height_controller',
        output='screen',
    )
    seen = set()

    def watch(action, name):
        def exited(event, context):
            router.exited(name, event.returncode)
            if (name != "storage_integration" or context.is_shutdown
                    or event.returncode == 0 or not checkpoint.is_file()):
                return None
            try:
                rec = json.loads(checkpoint.read_text())
                key = (rec["index"], rec["retries"])
                if (rec["stage"] != "INSERT" or key in seen or not 0 <= key[1] < 3):
                    print("[RESUME] no further restart for this attempt", flush=True)
                    return None
                seen.add(key)
            except Exception as exc:
                print(f"[RESUME] invalid checkpoint: {exc}", flush=True)
                return None
            print(f"[RESUME] index={key[0]} restart to operator wait in 2s", flush=True)
            child = process(True)
            return [*watch(child, name), TimerAction(period=2.0, actions=[child])]
        return [
            RegisterEventHandler(OnProcessIO(
                target_action=action,
                on_stdout=lambda event, n=name: router.output(n, 'stdout', event.text),
                on_stderr=lambda event, n=name: router.output(n, 'stderr', event.text),
            )),
            RegisterEventHandler(OnProcessExit(target_action=action, on_exit=exited)),
        ]

    handlers = []
    for action, name in ((manager, 'storage_list_trigger_node'),
                         (lift, 'height_controller'),
                         (storage_integration, 'storage_integration')):
        handlers.extend(watch(action, name))
    return LaunchDescription([
        DeclareLaunchArgument(
            'config_path',
            default_value=PROJECT_DIR + '/Retrieval_integration.yaml',
        ),
        *handlers,
        manager,
        lift,
        TimerAction(period=2.0, actions=[storage_integration]),
    ])
