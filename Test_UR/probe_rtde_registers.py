#!/usr/bin/env python3
"""
直接用 RTDE 协议 (端口 30004) 探测哪些输入寄存器被占用。
Probe the RTDE protocol (port 30004) directly to find which input registers are in use.

原理 / How it works:
  RTDE 的 CONTROL_PACKAGE_SETUP_INPUTS 请求会为每个变量返回一个类型字符串。
  若该变量已被别的 RTDE 客户端或现场总线占用，返回的类型是 "IN_USE" 而不是
  "INT32"/"DOUBLE"。ur_rtde 就是看到 IN_USE 才抛出那条报错。
  逐个变量探测即可精确定位是哪几个寄存器被占，从而判断占用者是谁。

  A SETUP_INPUTS request returns a type string per variable. A variable already
  claimed by another RTDE client or a fieldbus comes back as "IN_USE" instead of
  "INT32"/"DOUBLE". ur_rtde throws its error the moment it sees that. Probing one
  variable at a time pinpoints exactly which registers are taken.

只读，不上传脚本、不移动机器人。
Read-only: uploads no script and does not move the robot.
"""
import socket
import struct
import sys

ROBOT_IP = "192.168.15.1"
RTDE_PORT = 30004

RTDE_REQUEST_PROTOCOL_VERSION = 86  # 'V'
RTDE_CONTROL_PACKAGE_SETUP_INPUTS = 73  # 'I'
PROTOCOL_VERSION = 2


def send_packet(sock: socket.socket, ptype: int, payload: bytes = b"") -> None:
    """发送一个 RTDE 包。 Send one RTDE packet."""
    size = 3 + len(payload)
    sock.sendall(struct.pack(">HB", size, ptype) + payload)


def recv_packet(sock: socket.socket) -> tuple[int, bytes]:
    """接收一个 RTDE 包。 Receive one RTDE packet."""
    head = b""
    while len(head) < 3:
        chunk = sock.recv(3 - len(head))
        if not chunk:
            raise ConnectionError("连接被关闭 / connection closed")
        head += chunk
    size, ptype = struct.unpack(">HB", head)
    body = b""
    while len(body) < size - 3:
        chunk = sock.recv(size - 3 - len(body))
        if not chunk:
            raise ConnectionError("连接被关闭 / connection closed")
        body += chunk
    return ptype, body


def negotiate(sock: socket.socket) -> None:
    """协商协议版本 2。 Negotiate protocol version 2."""
    send_packet(sock, RTDE_REQUEST_PROTOCOL_VERSION, struct.pack(">H", PROTOCOL_VERSION))
    ptype, body = recv_packet(sock)
    if ptype != RTDE_REQUEST_PROTOCOL_VERSION or body[0] != 1:
        raise RuntimeError(f"协议版本协商失败 / version negotiation failed: {body!r}")


def probe_variable(sock: socket.socket, name: str) -> str:
    """单独探测一个输入变量，返回其类型字符串。 Probe one input variable; return its type."""
    send_packet(sock, RTDE_CONTROL_PACKAGE_SETUP_INPUTS, name.encode("utf-8"))
    ptype, body = recv_packet(sock)
    if ptype != RTDE_CONTROL_PACKAGE_SETUP_INPUTS:
        return f"<意外响应 type={ptype}>"
    # body[0] = recipe id, 其余是逗号分隔的类型串
    return body[1:].decode("utf-8", errors="replace")


def main() -> int:
    ip = sys.argv[1] if len(sys.argv) > 1 else ROBOT_IP

    print("=" * 68)
    print("RTDE 输入寄存器占用探测 / RTDE input register usage probe")
    print("=" * 68)
    print(f"目标 / target: {ip}:{RTDE_PORT}\n")

    names = []
    for i in range(48):
        names.append(f"input_int_register_{i}")
    for i in range(48):
        names.append(f"input_double_register_{i}")

    in_use, available, missing, other = [], [], [], []

    sock = socket.create_connection((ip, RTDE_PORT), timeout=5.0)
    try:
        negotiate(sock)
        print("✓ 协议版本 2 协商成功 / protocol v2 negotiated\n")

        for name in names:
            try:
                vtype = probe_variable(sock, name)
            except Exception as e:
                other.append((name, f"探测异常 {e}"))
                break
            if vtype == "IN_USE":
                in_use.append(name)
            elif vtype in ("INT32", "DOUBLE"):
                available.append(name)
            elif vtype == "NOT_FOUND":
                missing.append(name)
            else:
                other.append((name, vtype))
    finally:
        sock.close()

    print(f"可用 / available : {len(available)}")
    print(f"占用 / IN_USE    : {len(in_use)}")
    print(f"不存在 / NOT_FOUND: {len(missing)}")
    if other:
        print(f"其他 / other     : {len(other)}")

    if in_use:
        print("\n--- 被占用的寄存器 / registers IN USE ---")
        for name in in_use:
            print(f"  {name}")
    if other:
        print("\n--- 其他响应 / other responses ---")
        for name, vtype in other:
            print(f"  {name}: {vtype}")

    print("\n" + "=" * 68)
    if not in_use:
        print("所有输入寄存器都空闲 —— 占用者已消失，现在应该能正常连接。")
        print("All input registers are free - the occupier is gone; connect should work.")
    else:
        lower = [n for n in in_use if int(n.rsplit("_", 1)[1]) < 24]
        upper = [n for n in in_use if int(n.rsplit("_", 1)[1]) >= 24]
        print(f"低区 (0-23) 被占 {len(lower)} 个，高区 (24-47) 被占 {len(upper)} 个。")
        print(f"Lower range (0-23): {len(lower)} taken; upper range (24-47): {len(upper)} taken.")
        print()
        if lower and not upper:
            print("→ 只有低区被占：可用 FLAG_UPPER_RANGE_REGISTERS 绕开，无需改机器人配置。")
            print("→ Only the lower range is taken: FLAG_UPPER_RANGE_REGISTERS works around it.")
        elif lower and upper:
            print("→ 两个区都被占：必须在机器人端释放。占用者通常是：")
            print("   1) 示教器 Installation -> Fieldbus 里启用的 MODBUS / EtherNet/IP / PROFINET")
            print("   2) 另一个仍连着 30004 的 RTDE 客户端（别的机器、别的进程）")
            print("   3) 机器人上安装的 URCap 注册了 RTDE 输入配方")
            print("→ Both ranges taken: must be released on the robot side.")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n用户中断 / interrupted")
        sys.exit(130)
    except Exception as e:
        print(f"\n× 探测失败 / probe failed: {e}")
        sys.exit(1)
