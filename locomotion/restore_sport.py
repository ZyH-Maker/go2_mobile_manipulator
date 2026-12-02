"""安全恢复 Go2 原生 Sport（normal）模式；不发送站立或底层电机指令。"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import sys
import time

LOCK_PATH = '/tmp/go2_piper_s2r_live.lock'
API_CHECK_MODE = 1001
API_SELECT_MODE = 1002


def configure_dds_interface(interface):
    """Configure CycloneDDS for an explicit Go2 network interface before rclpy.init()."""
    if not Path('/sys/class/net', interface).exists():
        raise ValueError('网卡不存在：' + interface)
    os.environ['ROS_LOCALHOST_ONLY'] = '0'
    os.environ['RMW_IMPLEMENTATION'] = 'rmw_cyclonedds_cpp'
    os.environ['CYCLONEDDS_URI'] = (
        '<CycloneDDS><Domain><General><Interfaces>'
        '<NetworkInterface name="%s"/></Interfaces></General></Domain></CycloneDDS>'
        % interface
    )


def restore_sport_mode(mode='normal', timeout=6.0, settle=1.0,
                       discovery_wait=0.25, retry_interval=1.0,
                       check_interval=0.3, stop_flag=None):
    """Verify no /lowcmd publishers exist, send SelectMode(mode), and confirm via CheckMode."""
    import rclpy
    from rclpy.node import Node
    from unitree_api.msg import Request, Response

    if not mode or not isinstance(mode, str):
        raise ValueError('目标模式名称无效')
    if timeout <= 0:
        raise ValueError('超时时间必须为正数')
    if settle < 0:
        raise ValueError('等待时间不能为负数')

    def interrupted():
        return bool(stop_flag and stop_flag[0])

    owns_rclpy = not rclpy.ok()
    if owns_rclpy:
        rclpy.init()
    node = None
    try:
        node = Node('locopilot_restore_sport')
        api_pub = node.create_publisher(Request, '/api/motion_switcher/request', 1)
        pending_ids = set()
        matched_response = [None]
        last_req_id = [0]

        def on_response(msg):
            if msg.header.identity.id in pending_ids and matched_response[0] is None:
                matched_response[0] = msg

        node.create_subscription(Response, '/api/motion_switcher/response', on_response, 1)

        def spin_for(duration):
            end = time.monotonic() + max(0.0, duration)
            while rclpy.ok() and not interrupted() and time.monotonic() < end:
                rclpy.spin_once(node, timeout_sec=0.02)

        def ensure_not_interrupted():
            if interrupted():
                raise RuntimeError('操作者中断了 Sport 模式恢复')

        # Wait briefly for DDS graph discovery, then confirm zero /lowcmd publishers.
        if discovery_wait > 0:
            spin_for(min(discovery_wait, settle if settle > 0 else discovery_wait))
        ensure_not_interrupted()
        settle_deadline = time.monotonic() + settle
        pubs = node.count_publishers('/lowcmd')
        while pubs > 0 and rclpy.ok() and not interrupted() and time.monotonic() < settle_deadline:
            rclpy.spin_once(node, timeout_sec=0.02)
            pubs = node.count_publishers('/lowcmd')
        ensure_not_interrupted()
        if pubs > 0:
            raise RuntimeError(
                '检测到仍有 /lowcmd 发布者（数量=%d），拒绝恢复 Sport；请先彻底停止 HAL 或所有底层控制节点'
                % pubs
            )

        # Wait briefly for Go2's motion_switcher subscriber to match.
        match_deadline = time.monotonic() + min(1.5, timeout * 0.25)
        while (rclpy.ok() and not interrupted()
               and api_pub.get_subscription_count() == 0
               and time.monotonic() < match_deadline):
            rclpy.spin_once(node, timeout_sec=0.02)
        ensure_not_interrupted()

        def call_api(api_id, parameter, deadline, label):
            pending_ids.clear()
            matched_response[0] = None
            next_send = 0.0
            while rclpy.ok() and not interrupted() and time.monotonic() < deadline:
                now = time.monotonic()
                if now >= next_send:
                    req = Request()
                    req_id = time.time_ns()
                    if req_id <= last_req_id[0]:
                        req_id = last_req_id[0] + 1
                    last_req_id[0] = req_id
                    req.header.identity.id = req_id
                    req.header.identity.api_id = api_id
                    req.parameter = parameter
                    pending_ids.add(req_id)
                    api_pub.publish(req)
                    next_send = now + max(0.05, retry_interval)
                rclpy.spin_once(node, timeout_sec=0.02)
                if matched_response[0] is not None:
                    resp = matched_response[0]
                    if resp.header.status.code != 0:
                        raise RuntimeError(
                            '%s 被 Go2 拒绝（status.code=%s）'
                            % (label, resp.header.status.code)
                        )
                    return resp
            ensure_not_interrupted()
            raise TimeoutError('%s 超时：未收到 /api/motion_switcher/response 响应' % label)

        # Step 1: SelectMode(mode)
        select_resp = call_api(
            API_SELECT_MODE,
            json.dumps({'name': mode}),
            time.monotonic() + timeout,
            'SelectMode(%s)' % mode,
        )

        # Step 2: Confirm via CheckMode until active mode matches target or timeout.
        check_deadline = time.monotonic() + timeout
        last_name = None
        last_payload = None
        while rclpy.ok() and not interrupted() and time.monotonic() < check_deadline:
            check_resp = call_api(
                API_CHECK_MODE,
                '',
                check_deadline,
                'CheckMode',
            )
            try:
                payload = json.loads(check_resp.data) if check_resp.data else {}
            except (ValueError, TypeError) as exc:
                raise RuntimeError('CheckMode 返回非 JSON 数据：' + str(exc))
            last_payload = payload
            last_name = payload.get('name')
            if last_name == mode:
                return {
                    'mode': mode,
                    'select_code': int(select_resp.header.status.code),
                    'check_data': payload,
                }
            if check_interval > 0 and time.monotonic() < check_deadline:
                spin_for(min(check_interval, max(0.0, check_deadline - time.monotonic())))
        ensure_not_interrupted()
        raise TimeoutError(
            'CheckMode 未确认进入 %r 模式（最后返回：%r）' % (mode, last_payload)
        )
    finally:
        if node is not None:
            node.destroy_node()
        if owns_rclpy and rclpy.ok():
            rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--interface', help='Go2 DDS 网卡，例如 eth1（独立命令行运行时建议显式指定）')
    parser.add_argument('--mode', default='normal', help='要恢复的运动模式名称，默认 normal（原生 Sport）')
    parser.add_argument('--timeout', type=float, default=6.0, help='每步 RPC 等待超时（秒），默认 6.0')
    parser.add_argument('--settle', type=float, default=1.0, help='等待 /lowcmd 发布者归零的最长时间（秒），默认 1.0')
    parser.add_argument('--yes', action='store_true', help='跳过交互式安全确认提示')
    parser.add_argument('--lock-fd', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.interface:
        try:
            configure_dds_interface(args.interface)
        except ValueError as exc:
            parser.error(str(exc))

    if args.lock_fd is None:
        lock = open(LOCK_PATH, 'a')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close()
            parser.error('另一个 Go2/Piper 底盘控制程序正在运行，请先退出 run_base.py / base_controller.py 再恢复 Sport')
    else:
        lock = os.fdopen(args.lock_fd, 'a')

    stop_flag = [False]

    def handle_stop(signum, frame):
        stop_flag[0] = True

    signal.signal(signal.SIGINT, handle_stop)
    signal.signal(signal.SIGTERM, handle_stop)

    try:
        if not args.yes:
            print('恢复 Go2 原生 Sport（%s）前请确认：' % args.mode, flush=True)
            print('  1. 机器狗四腿已放平着地且周围安全；', flush=True)
            print('  2. 机载 PiPER 机械臂无干涉；', flush=True)
            print('  3. 本工具仅恢复待命模式，不会自动发送站立指令。', flush=True)
            try:
                answer = input('确认继续恢复？输入 yes 回车确认：').strip().lower()
            except EOFError:
                answer = ''
            if answer not in ('y', 'yes'):
                print('已取消恢复 Sport。', flush=True)
                raise SystemExit(1)

        print('正在检查 /lowcmd 发布者并请求恢复 Go2 模式：%s ...' % args.mode, flush=True)
        result = restore_sport_mode(
            mode=args.mode,
            timeout=args.timeout,
            settle=args.settle,
            stop_flag=stop_flag,
        )
        print('Go2 原生模式已恢复：%s（已通过 CheckMode 确认，未发送站立指令）。' % result['mode'], flush=True)
    except (RuntimeError, TimeoutError, ValueError) as exc:
        print('恢复 Go2 原生模式失败：' + str(exc), file=sys.stderr, flush=True)
        raise SystemExit(1)
    finally:
        lock.close()


if __name__ == '__main__':
    main()
