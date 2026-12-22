#!/usr/bin/env bash
# 失败时开/复用一个 issue，并指派给仓库所有者（指派一定会发邮件通知）。
# 用法：notify-failure.sh "<来源 workflow 名>"
set -u
SRC="$1"
RUN_URL="$GITHUB_SERVER_URL/$GITHUB_REPOSITORY/actions/runs/$GITHUB_RUN_ID"
if [ "${AUTH_BROKEN:-}" = "1" ]; then
  TITLE="Claude token 失效：周更会失败，请刷新"
  BODY=$(printf '%s\n' \
    "**$SRC** 检测到 Claude 凭据失效（被吊销或过期）。" "" \
    "日志：$RUN_URL" "" \
    "在本机终端执行：" "" \
    '```bash' \
    "claude setup-token" \
    "gh secret set CLAUDE_CODE_OAUTH_TOKEN --repo $GITHUB_REPOSITORY --body \"<token>\"" \
    "gh workflow run weekly-update.yml --repo $GITHUB_REPOSITORY" \
    '```' "" \
    "刷新后下一次每日探测通过会自动关闭本 issue。")
else
  TITLE="自动更新任务失败"
  BODY=$(printf '%s\n' \
    "**$SRC** 失败（非认证问题，已自动重试过）。" "" \
    "日志：$RUN_URL" "" \
    "周五失败的话周一会自动补跑；也可手动：\`gh workflow run weekly-update.yml --repo $GITHUB_REPOSITORY\`")
fi

for attempt in 1 2 3; do
  EXISTING=$(gh issue list --repo "$GITHUB_REPOSITORY" --state open --limit 100 \
    --json number,title --jq "map(select(.title == \"$TITLE\")) | .[0].number // empty") && break
  sleep 10
done
if [ -n "${EXISTING:-}" ]; then
  gh issue comment "$EXISTING" --repo "$GITHUB_REPOSITORY" --body "$BODY"
  echo "🔔 已在 issue #$EXISTING 追加提醒"
else
  gh issue create --repo "$GITHUB_REPOSITORY" --title "$TITLE" --body "$BODY" \
    --assignee "$GITHUB_REPOSITORY_OWNER"
  echo "🔔 已创建 issue 并指派给 $GITHUB_REPOSITORY_OWNER"
fi
