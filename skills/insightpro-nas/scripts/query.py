"""Read a small page or a set of paper cards from the private InsightPro NAS."""

import argparse
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
from urllib.parse import urlencode


BASE = "https://pbtmcloud.cn:9445/api/v1/"
CREDENTIALS = Path.home() / ".config/insightpro-nas/client.json"
ID = r"[A-Za-z0-9_-][A-Za-z0-9_.-]*"
FILTERS = "q fields mode sort limit offset after"
ROUTES = {
    "domains": "q limit offset",
    "domains/search": "q evidence lang limit",
    "search/semantic": "q kind unit sort lang limit",
    rf"domains/{ID}/(insights|problems)": FILTERS,
    rf"domains/{ID}/papers": "q limit after",
    "search": "q kind unit fields mode sort limit offset",
    "entries": FILTERS + " kind unit",
    "papers/by-arxiv": "id",
    rf"stats|domains/{ID}|entries/{ID}|papers/[0-9]{{1,20}}": "",
}


def request_parts(route, arguments):
    if route == "papers/batch":
        if not 1 <= len(arguments) <= 5 or not all(re.fullmatch(r"[0-9]{1,20}", n) for n in arguments):
            raise ValueError("papers/batch 需要 1 至 5 个数字论文 ID，以空格分隔。")
        return BASE + route, json.dumps({"ids": arguments})

    for pattern, names in ROUTES.items():
        if re.fullmatch(pattern, route):
            break
    else:
        raise ValueError("未知接口。请使用相对于 /api/v1/ 的只读路径。")
    allowed = names.split()
    params = {}
    for argument in arguments:
        key, separator, value = argument.partition("=")
        if not separator or not value or key not in allowed or key in params:
            raise ValueError("查询参数应为该接口支持的、不重复的 key=value。")
        params[key] = value
    if route in ("domains/search", "search/semantic"):
        if not params.get("q", "").strip() or len(params["q"]) > 500 or params.get("lang", "en") != "en":
            raise ValueError("语义检索需要 1 至 500 个字符的 q；本快照只返回英文记录。")
        if "evidence" in params and not re.fullmatch(r"[0-5]", params["evidence"]):
            raise ValueError("每个领域 evidence 范围为 0 至 5。")
    if "limit" in allowed:
        limit = params.setdefault("limit", "5")
        if not re.fullmatch(r"[0-9]{1,2}", limit) or not 1 <= int(limit) <= 20:
            raise ValueError("每页 limit 范围为 1 至 20。")
    query = "?" + urlencode(params) if params else ""
    return BASE + route + query, None


def read_token():
    with CREDENTIALS.open(encoding="utf-8") as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("客户端凭据必须是当前用户私有的普通文件（建议权限 0600）。")
        config = json.load(handle)
    token = config.get("token") if isinstance(config, dict) else None
    if not isinstance(token, str) or not re.fullmatch(r"[A-Za-z0-9._~+/\-]+=*", token):
        raise ValueError("客户端凭据缺少有效的 Bearer token。")
    return token


def fetch(url, body, *, raw=False):
    if not url.startswith(BASE):
        raise ValueError("NAS credentials may only be used at the fixed NAS API root.")
    # Feed the header on stdin. Ignore curlrc and proxies, and never follow redirects.
    curl = [
        "/usr/bin/curl", "-q", "-6", "--noproxy", "*", "--proto", "=https",
        "--silent", "--show-error", "--connect-timeout", "6", "--max-time", "25",
        "--max-filesize", "524288", "--header", "@-", "--write-out", "\n%{http_code}",
    ]
    if body is not None:
        curl.extend(["--header", "Content-Type: application/json", "--data-binary", body])
    header = f"Authorization: Bearer {read_token()}\n".encode("ascii")
    result = subprocess.run(curl + ["--url", url], input=header, capture_output=True)
    if result.returncode == 63:
        raise ValueError("响应超过 512 KiB。减小 limit 或分开读取论文。")
    if result.returncode:
        raise ValueError(f"NAS 连接失败（curl {result.returncode}）。检查本机 IPv6、DNS、TLS 和 9445 端口。")
    payload, _, status = result.stdout.rpartition(b"\n")
    if status != b"200":
        hints = {
            b"400": "检查参数、分页方式和 ID。", b"401": "检查本机凭据是否有效。",
            b"404": "请从上一步返回结果重新核对 ID。", b"503": "NAS 索引暂时不可用。",
        }
        raise ValueError(f"NAS HTTP {status.decode('ascii')}。" + hints.get(status, "检查 NAS 服务状态。"))
    envelope = json.loads(payload)
    if not isinstance(envelope, dict) or envelope.get("ok") is not True or "data" not in envelope:
        raise ValueError("NAS 返回的 JSON 缺少成功标志或 data。")
    return payload if raw else envelope


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="例如 domains 'q=knowledge distillation' limit=3 或 papers/batch 123 456",
    )
    parser.add_argument("route", help="相对于 /api/v1/ 的路径，如 domains、search、entries/实际ID")
    parser.add_argument("arguments", nargs="*", help="key=value 查询参数，papers/batch 接受数字 ID")
    args = parser.parse_args()
    try:
        result = fetch(*request_parts(args.route, args.arguments))
    except (OSError, ValueError) as error:
        parser.exit(1, f"InsightPro: {error}\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
