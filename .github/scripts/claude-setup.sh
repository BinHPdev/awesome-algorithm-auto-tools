#!/usr/bin/env bash
# 安装 Claude CLI 并真打一次请求验证凭据。两个 workflow 共用。
# 退出码：0 正常；1 凭据失效（需人工刷新 token）；2 其他故障。
set -u
KNOWN_GOOD="2.1.353"   # 最近一次验证可用的版本，最新版跑不通时退回它

if [ -z "${CLAUDE_CODE_OAUTH_TOKEN:-}" ] && [ -z "${ANTHROPIC_API_KEY:-}" ]; then
  echo "❌ 既没有 CLAUDE_CODE_OAUTH_TOKEN 也没有 ANTHROPIC_API_KEY"
  echo "AUTH_BROKEN=1" >> "${GITHUB_ENV:-/dev/null}"
  exit 1
fi

install() { npm install -g "@anthropic-ai/claude-code@$1" > /tmp/npm.log 2>&1 || { cat /tmp/npm.log; return 1; }; }

probe() {
  claude -p "Reply with exactly: OK" --max-turns 1 --output-format text \
    --allowedTools "" < /dev/null > /tmp/probe.log 2>&1
}

is_auth_error() { grep -qiE 'revoked|expired|401|Not logged in|invalid.*(token|api key)|authentication' /tmp/probe.log; }

for ver in latest "$KNOWN_GOOD"; do
  for attempt in 1 2 3; do
    if install "$ver"; then break; fi
    echo "npm install $ver 失败，20s 后重试（$attempt/3）"; sleep 20
  done
  command -v claude > /dev/null || { echo "⚠️ claude@$ver 未装上"; continue; }
  echo "Claude CLI: $(claude --version 2>/dev/null)"

  for attempt in 1 2 3; do
    if probe; then echo "✅ 凭据有效（claude@$ver）"; exit 0; fi
    if is_auth_error; then
      echo "❌ 凭据失效："; sed 's/^/   /' /tmp/probe.log | head -20
      echo "   刷新：claude setup-token"
      echo "         gh secret set CLAUDE_CODE_OAUTH_TOKEN --repo $GITHUB_REPOSITORY --body \"<token>\""
      echo "AUTH_BROKEN=1" >> "${GITHUB_ENV:-/dev/null}"
      exit 1
    fi
    echo "⚠️ 探测失败（非认证错误，$attempt/3）："; sed 's/^/   /' /tmp/probe.log | head -10
    sleep 30
  done
  echo "⚠️ claude@$ver 持续失败，尝试退回已验证版本"
done
echo "❌ 最新版和已验证版本 $KNOWN_GOOD 都跑不通"
exit 2
